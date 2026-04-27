#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/fill.h>

#include "cnf.h"
#include "formula.cuh"
#include "solver.cuh" 

#define RAW_PTR thrust::raw_pointer_cast

namespace {
    struct Args {
        std::string_view input{};

        std::size_t blocks = 1;
        std::size_t threads = 32;

        std::size_t max_learned_clauses = 65536;
        std::size_t max_learned_lits = 0;

        bool quiet = false;

        explicit Args(std::vector<std::string_view> const& arg_view) {
            for (auto i = 1; i < arg_view.size(); ++i) {
                auto& a = arg_view[i];

                auto key_val = [&](auto key) -> auto {
                    if (i + 1 >= arg_view.size()) {
                        std::fprintf(stderr, "missing value for key %s\n", key.data());
                        std::exit(2);
                    }

                    i += 1;
                    return arg_view[i];
                    };

                if (a == "-i" || a == "--input") {
                    input = key_val(a);
                }
                else if (a == "-b" || a == "--blocks") {
                    blocks = std::atoi(key_val(a).data());
                }
                else if (a == "-t" || a == "--threads") {
                    threads = std::atoi(key_val(a).data());
                }
                else if (a == "-q" || a == "--quiet") {
                    quiet = true;
                }
                else if (a == "--max-learned-clauses") {
                    max_learned_clauses = std::atoi(key_val(a).data());
                }
                else if (a == "--max-learned-lits") {
                    max_learned_lits = std::atoi(key_val(a).data());
                }
                else if (a == "-h" || a == "--help") {
                    std::printf("thrusted: portfolio CDCL on GPU\n"
                        "  -i, --input <file>           DIMACS CNF file (required)\n"
                        "  -b, --blocks N               grid blocks (default 1)\n"
                        "  -t, --threads N              threads per block (default 32)\n"
                        "  -q, --quiet                  suppress info output\n"
                        "      --max-learned-clauses N  per-thread learned-clause cap (auto)\n"
                        "      --max-learned-lits N     per-thread learned-literal cap (auto)\n");
                    std::exit(0);
                }
                else {
                    std::fprintf(stderr, "unknown arg: %s\n", a.data());
                    std::exit(2);
                }
            }

            if (input.empty()) {
                std::fprintf(stderr, "input file required (-i <file>)\n");
                std::exit(2);
            }

            if (blocks < 1 || threads < 1) {
                std::fprintf(stderr, "blocks and threads must be >= 1\n");
                std::exit(2);
            }
        };
    };

    bool verify_assignment(ParsedCnf const& cnf, std::vector<LitVal> const& assignment)
    {
        for (auto c = 0; c < cnf.n_clauses; ++c) {
            bool sat = false;

            for (int lit : cnf.clauseLits(c)) {
                auto v = static_cast<size_t>(std::abs(lit)) - 1;
                LitVal want = (lit > 0) ? LitVal::T : LitVal::F;

                if (assignment[v] == want) {
                    sat = true;
                    break;
                }
            }

            if (!sat) {
                return false;
            }
        }

        return true;
    }

    void print_solution(std::size_t n_vars, std::vector<LitVal> const& assignment)
    {
        for (auto v = 0; v < n_vars; ++v) {
            int sign_lit = (assignment[v] == LitVal::F) ? -1 : +1;
            std::printf("%d ", sign_lit * (static_cast<int>(v) + 1));
        }
        std::printf("0\n");
    }

    bool cuda_check(cudaError_t err, const char* what)
    {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "cuda error (%s): %s\n", what, cudaGetErrorString(err));
        }

        return err == cudaSuccess;
    }

} // namespace

int main(int argc, const char* argv[])
{
    Args args({ argv, argv + static_cast<std::ptrdiff_t>(argc) });
    ParsedCnf cnf(args.input);

    if (!args.quiet) {
        std::printf("Input: %s  vars=%zu  clauses=%zu  blocks=%zu  threads=%zu\n",
            args.input.data(), cnf.n_vars, cnf.n_clauses, args.blocks, args.threads);
    }

    std::size_t orig_n_clauses = cnf.n_clauses;
    std::size_t orig_n_lits = cnf.literals_flat.size();
    if (cnf.preprocess() == ParsedCnf::PreprocessResult::UNSAT) {
        std::printf("UNSATISFIABLE\n");
        return 0;
    }

    if (!args.quiet) {
        std::printf("Preprocess: clauses %zu -> %zu, lits %zu -> %zu\n",
            orig_n_clauses, cnf.n_clauses, orig_n_lits, cnf.literals_flat.size());
    }

    if (cnf.n_clauses == 0) {
        std::printf("SATISFIABLE\n");

        for (std::size_t v = 0; v < cnf.n_vars; ++v) {
            std::printf("%zu ", v + 1);
        }

        std::printf("0\nSolution was verified\n");
        return 0;
    }

    FlatFormula flat(cnf);

    std::size_t n_threads_total = args.blocks * args.threads;
    std::size_t arena_cap = n_threads_total * cnf.n_vars;

    auto assignment = thrust::device_vector<LitVal>(arena_cap);
    auto decision_lit = thrust::device_vector<Lit>(arena_cap);
    auto phase = thrust::device_vector<LitVal>(arena_cap);
    auto activity = thrust::device_vector<float>(arena_cap, 0.0);

    thrust::fill(assignment.begin(), assignment.end(), LitVal::U);
    thrust::fill(phase.begin(), phase.end(), LitVal::T);

    // Two-watched-literals arenas.
    // Bucket "lit_idx(L) = 2*(|L|-1) + (L>0 ? 0 : 1)" holds watchers of clauses watching L.
    // Per-thread bucket capacity = number of clauses containing that signed lit (a clause
    // can only watch lits it actually contains, so initial occurrence count is the upper
    // bound). Per-thread total watcher storage = total lit occurrences = literals_flat.size().

    std::size_t total_lit_occ = cnf.literals_flat.size();
    std::size_t n_lits_idx = 2 * cnf.n_vars;

    auto h_watch_offset = std::vector<std::size_t>(n_lits_idx + 1, 0);
    {
        // count occurrences per Lit bucket
        for (auto d : cnf.literals_flat) {
            h_watch_offset[Lit::fromDimacs(d).idx() + 1] += 1;
        }
        // prefix-sum into start offsets
        for (std::size_t i = 1; i <= n_lits_idx; i += 1) {
            h_watch_offset[i] += h_watch_offset[i - 1];
        }
    }

    auto watch_offset = thrust::device_vector<std::size_t>(h_watch_offset);

    std::size_t watch_data_cap = n_threads_total * total_lit_occ;
    std::size_t watch_size_cap = n_threads_total * n_lits_idx;
    std::size_t watched_pos_cap = n_threads_total * 2 * cnf.n_clauses;
    std::size_t trail_cap = n_threads_total * cnf.n_vars;
    std::size_t trail_lim_cap = n_threads_total * cnf.n_vars;

    auto watch_data = thrust::device_vector<Watcher>(watch_data_cap);
    auto watch_size = thrust::device_vector<std::size_t>(watch_size_cap);
    auto watched_pos = thrust::device_vector<std::size_t>(watched_pos_cap);
    auto trail = thrust::device_vector<Lit>(trail_cap);
    auto trail_lim = thrust::device_vector<std::size_t>(trail_lim_cap);

    // --- CDCL arenas (per-var analysis metadata) ---

    auto reason = thrust::device_vector<int>(arena_cap);
    auto level = thrust::device_vector<int>(arena_cap);
    auto seen = thrust::device_vector<std::uint8_t>(arena_cap, 0);
    auto to_clear = thrust::device_vector<Var>(arena_cap);
    auto learn_buf = thrust::device_vector<Lit>(arena_cap);

    // --- Learned-clause storage caps ---

    std::size_t mlc = args.max_learned_clauses;
    std::size_t avg_clause_len = cnf.n_clauses == 0 ? 3 : (total_lit_occ + cnf.n_clauses - 1) / cnf.n_clauses;
    
    std::size_t mll = args.max_learned_lits;
    if (mll == 0) {
        mll = mlc * std::max<std::size_t>(avg_clause_len, 2) * 3 / 2;
    }

    if (cnf.n_clauses + mlc > static_cast<std::size_t>(INT_MAX)) {
        std::fprintf(stderr, "n_clauses + max_learned_clauses overflows int (cap raises beyond INT_MAX)\n");
        return 3;
    }

    // Learned-clause watcher arena.
    // Per-bucket capacity is occurrence-weighted: high-occurrence lits get more headroom
    // because learned clauses preferentially involve high-activity (hence high-occurrence)
    // vars. Plus a small floor so cold buckets aren't starved.
    constexpr std::size_t LEARNED_PAD_FLOOR = 4;
    auto h_learned_watch_offset = std::vector<std::size_t>(n_lits_idx + 1, 0);
    
    {
        std::size_t total_lit_occ_or_one = total_lit_occ == 0 ? 1 : total_lit_occ;
        for (std::size_t b = 0; b < n_lits_idx; ++b) {
            std::size_t occ = h_watch_offset[b + 1] - h_watch_offset[b];
            std::size_t pad = (2 * mlc * occ + total_lit_occ_or_one - 1) / total_lit_occ_or_one + LEARNED_PAD_FLOOR;
            h_learned_watch_offset[b + 1] = h_learned_watch_offset[b] + pad;
        }
    }
    
    std::size_t total_learned_watcher_per_thread = h_learned_watch_offset[n_lits_idx];

    auto learned_watch_offset = thrust::device_vector<std::size_t>(h_learned_watch_offset);
    auto learned_watch_data = thrust::device_vector<Watcher>(n_threads_total * total_learned_watcher_per_thread);
    auto learned_watch_size = thrust::device_vector<std::size_t>(watch_size_cap, 0);

    auto learned_lits = thrust::device_vector<Lit>(n_threads_total * mll);
    auto learned_offsets = thrust::device_vector<std::size_t>(n_threads_total * (mlc + 1), 0);
    auto learned_lbd = thrust::device_vector<std::uint16_t>(n_threads_total * mlc);
    auto learned_activity = thrust::device_vector<float>(n_threads_total * mlc, 0.0f);

    if (!args.quiet) {
        std::size_t bytes =
            sizeof(LitVal) * arena_cap +
            sizeof(Lit) * arena_cap +
            sizeof(LitVal) * arena_cap +
            sizeof(float) * arena_cap +
            sizeof(Watcher) * watch_data_cap +
            sizeof(std::size_t) * watch_size_cap +
            sizeof(std::size_t) * watched_pos_cap +
            sizeof(Lit) * trail_cap +
            sizeof(std::size_t) * trail_lim_cap +
            sizeof(std::size_t) * (n_lits_idx + 1) +
            sizeof(int) * arena_cap +                     // reason
            sizeof(int) * arena_cap +                     // level
            sizeof(std::uint8_t) * arena_cap +            // seen
            sizeof(Var) * arena_cap +                     // to_clear
            sizeof(Lit) * arena_cap +                     // learn_buf
            sizeof(Lit) * n_threads_total * mll +
            sizeof(std::size_t) * n_threads_total * (mlc + 1) +
            sizeof(std::uint16_t) * n_threads_total * mlc +
            sizeof(float) * n_threads_total * mlc +
            sizeof(Watcher) * n_threads_total * total_learned_watcher_per_thread +
            sizeof(std::size_t) * watch_size_cap +        // learned_watch_size
            sizeof(std::size_t) * (n_lits_idx + 1);       // learned_watch_offset
        std::printf("Arenas: ~%.2f MB device memory (lit_occ=%zu, threads=%zu, mlc=%zu, mll=%zu, learn_watchers/thread=%zu)\n",
            bytes / (1024.0 * 1024.0), total_lit_occ, n_threads_total, mlc, mll, total_learned_watcher_per_thread);
    }

    auto terminate_flag = thrust::device_vector<int>(1, 0);
    auto winner_thread = thrust::device_vector<int>(1, -1);
    auto result_status = thrust::device_vector<int>(1, VERDICT_UNDEF);

    ArenaCtx arena{
        .assignment = RAW_PTR(assignment.data()),
        .decision_lit = RAW_PTR(decision_lit.data()),
        .phase = RAW_PTR(phase.data()),
        .activity = RAW_PTR(activity.data()),
        .trail = RAW_PTR(trail.data()),
        .trail_lim = RAW_PTR(trail_lim.data()),
        .twl = {
            .watch_data = RAW_PTR(watch_data.data()),
            .watch_size = RAW_PTR(watch_size.data()),
            .watched_pos = RAW_PTR(watched_pos.data()),
            .learned_watch_data = RAW_PTR(learned_watch_data.data()),
            .learned_watch_size = RAW_PTR(learned_watch_size.data()),
            .watch_offset = RAW_PTR(watch_offset.data()),
            .learned_watch_offset = RAW_PTR(learned_watch_offset.data()),
        },
        .cdcl = {
            .reason = RAW_PTR(reason.data()),
            .level = RAW_PTR(level.data()),
            .seen = RAW_PTR(seen.data()),
            .to_clear = RAW_PTR(to_clear.data()),
            .learn_buf = RAW_PTR(learn_buf.data()),
            .mlc = mlc,
            .mll = mll,
            .learned_lits = RAW_PTR(learned_lits.data()),
            .learned_offsets = RAW_PTR(learned_offsets.data()),
            .learned_lbd = RAW_PTR(learned_lbd.data()),
            .learned_activity = RAW_PTR(learned_activity.data()),
        },
    };

    auto t0 = std::chrono::steady_clock::now();

    portfolio_dpll<< <args.blocks, args.threads >> >(
        flat.view(),
        static_cast<int>(n_threads_total),
        arena,
        RAW_PTR(terminate_flag.data()),
        RAW_PTR(winner_thread.data()),
        RAW_PTR(result_status.data())
    );

    if (!cuda_check(cudaGetLastError(), "kernel launch")) {
        return 1;
    }

    if (!cuda_check(cudaDeviceSynchronize(), "kernel sync")) {
        return 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int h_status = result_status[0];
    int h_winner = winner_thread[0];

    if (!args.quiet) {
        std::printf("Solved in %.2f ms (winner=thread %d)\n", ms, h_winner);
    }

    if (h_status == VERDICT_UNSAT) {
        std::printf("UNSATISFIABLE\n");
        return 0;
    }

    if (h_status == VERDICT_SAT) {
        std::printf("SATISFIABLE\n");
        std::vector<LitVal> h_assign(cnf.n_vars);

        thrust::copy(
            assignment.begin() + static_cast<size_t>(h_winner) * cnf.n_vars,
            assignment.begin() + static_cast<size_t>(h_winner + 1) * cnf.n_vars,
            h_assign.begin()
        );

        print_solution(cnf.n_vars, h_assign);

        bool verified = verify_assignment(cnf, h_assign);
        std::printf("Solution %s\n", verified ? "was verified" : "was not verified");

        return verified ? 0 : 4;
    }

    std::fprintf(stderr, "UNDEF — no thread terminated (this should not happen for plain DPLL)\n");
    return 5;
}
