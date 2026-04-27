#include <algorithm>
#include <chrono>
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

namespace {
    struct Args {
        std::string_view input{};
        std::size_t blocks = 1;
        std::size_t threads = 32;
        bool quiet = false;

        explicit Args(std::vector<std::string_view> const& arg_view) {
            for (auto i = 1; i < arg_view.size(); ++i) {
                auto a = arg_view[i];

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
                else if (a == "-h" || a == "--help") {
                    std::printf("thrusted: portfolio DPLL on GPU\n"
                        "  -i, --input <file>   DIMACS CNF file (required)\n"
                        "  -b, --blocks N       grid blocks (default 1)\n"
                        "  -t, --threads N      threads per block (default 32)\n"
                        "  -q, --quiet          suppress info output\n");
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

            std::size_t begin = cnf.clause_offsets[c];
            std::size_t end = cnf.clause_offsets[c + 1];

            for (auto k = begin; k < end; ++k) {
                int lit = cnf.literals_flat[k];
                std::size_t v = std::abs(lit) - 1;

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
    auto branched = thrust::device_vector<uint8_t>(arena_cap);
    auto phase = thrust::device_vector<LitVal>(arena_cap);
    auto var_order = thrust::device_vector<std::size_t>{};

    thrust::fill(assignment.begin(), assignment.end(), LitVal::U);
    thrust::fill(branched.begin(), branched.end(), 0);
    thrust::fill(phase.begin(), phase.end(), LitVal::T);

    {
        auto h_orders = std::vector<std::size_t>(arena_cap);

        for (size_t t = 0; t < n_threads_total; ++t) {
            auto perm = std::vector<std::size_t>(cnf.n_vars);

            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), std::mt19937(static_cast<uint32_t>(t) ^ 0x9E3779B9u));
            std::copy(perm.begin(), perm.end(), h_orders.begin() + t * cnf.n_vars);
        }

        var_order = h_orders;
    }

    // --- Two-watched-literals arenas ---
    //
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

    if (!args.quiet) {
        std::size_t bytes =
            sizeof(LitVal) * arena_cap +
            sizeof(Lit) * arena_cap +
            sizeof(uint8_t) * arena_cap +
            sizeof(LitVal) * arena_cap +
            sizeof(std::size_t) * arena_cap +
            sizeof(Watcher) * watch_data_cap +
            sizeof(std::size_t) * watch_size_cap +
            sizeof(std::size_t) * watched_pos_cap +
            sizeof(Lit) * trail_cap +
            sizeof(std::size_t) * trail_lim_cap +
            sizeof(std::size_t) * (n_lits_idx + 1);
        std::printf("Arenas: ~%.2f MB device memory (lit_occ=%zu, threads=%zu)\n",
            bytes / (1024.0 * 1024.0), total_lit_occ, n_threads_total);
    }

    auto terminate_flag = thrust::device_vector<int>(1, 0);
    auto winner_thread = thrust::device_vector<int>(1, -1);
    auto result_status = thrust::device_vector<int>(1, VERDICT_UNDEF);

    ArenaCtx arena{
        .assignment = thrust::raw_pointer_cast(assignment.data()),
        .decision_lit = thrust::raw_pointer_cast(decision_lit.data()),
        .branched = thrust::raw_pointer_cast(branched.data()),
        .phase = thrust::raw_pointer_cast(phase.data()),
        .var_order = thrust::raw_pointer_cast(var_order.data()),
        .watch_data = thrust::raw_pointer_cast(watch_data.data()),
        .watch_size = thrust::raw_pointer_cast(watch_size.data()),
        .watched_pos = thrust::raw_pointer_cast(watched_pos.data()),
        .trail = thrust::raw_pointer_cast(trail.data()),
        .trail_lim = thrust::raw_pointer_cast(trail_lim.data()),
        .watch_offset = thrust::raw_pointer_cast(watch_offset.data()),
    };

    auto t0 = std::chrono::steady_clock::now();

    portfolio_dpll<< <args.blocks, args.threads >> >(
        flat.view(),
        static_cast<int>(n_threads_total),
        arena,
        thrust::raw_pointer_cast(terminate_flag.data()),
        thrust::raw_pointer_cast(winner_thread.data()),
        thrust::raw_pointer_cast(result_status.data())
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
