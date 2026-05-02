#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <cuda/std/span>

#include <thrust/device_vector.h>
#include <thrust/fill.h>

#include "cnf.h"
#include "config.cuh"
#include "formula.cuh"
#include "partition.cuh"
#include "solver.cuh"

namespace {
    template <typename T>
    auto raw_ptr(thrust::device_vector<T>& v) -> T* {
        return thrust::raw_pointer_cast(v.data());
    }

    template <typename T>
    auto vec_span(thrust::device_vector<T>& v) -> cu::span<T> {
        return { thrust::raw_pointer_cast(v.data()), v.size() };
    }

    template <typename T>
    auto vec_cspan(thrust::device_vector<T> const& v) -> cu::span<const T> {
        return { thrust::raw_pointer_cast(v.data()), v.size() };
    }

    class DeviceVecFactory {
    public:
        template<typename T>
        auto vec(std::size_t n) -> thrust::device_vector<T> {
            m_bytes += sizeof(T) * n;
            return thrust::device_vector<T>(n);
        }

        template<typename T>
        auto vec(std::size_t n, T const& fill) -> thrust::device_vector<T> {
            m_bytes += sizeof(T) * n;
            return thrust::device_vector<T>(n, fill);
        }

        template<typename T>
        auto vec(std::vector<T> const& src) -> thrust::device_vector<T> {
            m_bytes += sizeof(T) * src.size();
            return thrust::device_vector<T>(src);
        }

        std::size_t getAllocatedBytes() const { return m_bytes; }

    private:
        std::size_t m_bytes = 0;
    };

    enum class Mode { Portfolio, Partition };

    struct Args {
        std::string_view input{};
        std::string configPath{};
        bool configPathExplicit = false;

        std::size_t blocks = 1;
        std::size_t threads = 32;
        bool blocksExplicit = false;
        bool threadsExplicit = false;

        Mode mode = Mode::Portfolio;
        std::size_t cubeVars = 0;
        bool cubeVarsExplicit = false;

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
                    blocksExplicit = true;
                }
                else if (a == "-t" || a == "--threads") {
                    threads = std::atoi(key_val(a).data());
                    threadsExplicit = true;
                }
                else if (a == "-q" || a == "--quiet") {
                    quiet = true;
                }
                else if (a == "-c" || a == "--config") {
                    configPath = std::string{ key_val(a) };
                    configPathExplicit = true;
                }
                else if (a == "-m" || a == "--mode") {
                    auto v = key_val(a);
                    if (v == "portfolio") {
                        mode = Mode::Portfolio;
                    }
                    else if (v == "partition") {
                        mode = Mode::Partition;
                    }
                    else {
                        std::fprintf(stderr, "unknown mode: %s (expected portfolio|partition)\n", v.data());
                        std::exit(2);
                    }
                }
                else if (a == "--cube-vars") {
                    cubeVars = static_cast<std::size_t>(std::atoi(key_val(a).data()));
                    cubeVarsExplicit = true;
                }
                else if (a == "-h" || a == "--help") {
                    std::printf("thrusted: CDCL on GPU\n"
                        "  -i, --input <file>           DIMACS CNF file (required)\n"
                        "  -b, --blocks N               grid blocks (default 1; ignored in --mode partition)\n"
                        "  -t, --threads N              threads per block (default 32; ignored in --mode partition)\n"
                        "  -m, --mode portfolio|partition  dispatch mode (default portfolio)\n"
                        "      --cube-vars K            partition mode: cube vars (1..30); grid is auto-derived to give 2^K threads total\n"
                        "  -c, --config <file>          TOML config (default: ./config.toml)\n"
                        "  -q, --quiet                  suppress info output\n");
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

            if (mode == Mode::Partition) {
                if (!cubeVarsExplicit) {
                    std::fprintf(stderr, "--mode partition requires --cube-vars K\n");
                    std::exit(2);
                }
                if (cubeVars < 1 || cubeVars > 30) {
                    std::fprintf(stderr, "--cube-vars must be in [1, 30] (got %zu)\n", cubeVars);
                    std::exit(2);
                }

                if ((blocksExplicit || threadsExplicit) && !quiet) {
                    std::fprintf(stderr, "warning: -b/-t are ignored in --mode partition; grid is derived from --cube-vars\n");
                }

                // Auto-derive: cap threads/block at 256, expand blocks for k > 8.
                // Smaller k values keep everything in a single block. b*t == 2^k by
                // construction since both factors are powers of two.
                std::size_t total = std::size_t{ 1 } << cubeVars;
                threads = std::min<std::size_t>(total, 256);
                blocks = total / threads;
            }
            else if (cubeVarsExplicit) {
                std::fprintf(stderr, "warning: --cube-vars ignored outside --mode partition\n");
            }

            if (configPath.empty()) {
                configPath = "config.toml";
            }
        };
    };

    // Format a u64 with thousands separators (locale-independent).
    std::string fmt_u64(std::uint64_t n)
    {
        auto s = std::to_string(n);
        for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(s.size()) - 3; i > 0; i -= 3) {
            s.insert(s.begin() + i, ',');
        }
        return s;
    }

    struct StatColumn {
        const char* name;
        std::vector<std::uint64_t> values;
        bool show_threads_with = false; // for thrash signals
    };

    void summarize(StatColumn& col, std::uint64_t& total, std::uint64_t& min, std::uint64_t& max, double& mean, std::size_t& nonzero)
    {
        total = 0; min = std::numeric_limits<std::uint64_t>::max(); max = 0; nonzero = 0;
        for (auto v : col.values) {
            total += v;
            if (v < min) min = v;
            if (v > max) max = v;
            if (v != 0) nonzero += 1;
        }
        if (col.values.empty()) { min = 0; }
        mean = col.values.empty() ? 0.0 : static_cast<double>(total) / static_cast<double>(col.values.size());
    }

    void print_stats_summary(std::size_t n_threads, std::vector<StatColumn> const& cols, std::vector<int> const& exit_reason, double wall_ms, int sm_clock_khz)
    {
        std::printf("Stats (across %zu thread%s):\n", n_threads, n_threads == 1 ? "" : "s");

        // Column-name width (max over all rows) for tidy alignment.
        std::size_t name_w = 0;
        for (auto const& c : cols) {
            name_w = std::max(name_w, std::strlen(c.name));
        }

        for (auto const& c : cols) {
            std::uint64_t total, min, max; double mean; std::size_t nonzero;
            // unsafe_const cast — summarize doesn't mutate `values`, but signature wants non-const.
            auto& mut = const_cast<StatColumn&>(c);
            summarize(mut, total, min, max, mean, nonzero);

            std::printf("  %-*s total=%-15s min=%-12s max=%-12s mean=%.0f",
                static_cast<int>(name_w), c.name,
                fmt_u64(total).c_str(),
                fmt_u64(min).c_str(),
                fmt_u64(max).c_str(),
                mean);
            if (c.show_threads_with) {
                std::printf("  threads_with=%zu", nonzero);
            }
            std::printf("\n");
        }

        // Wallclock pct for the two cycle counters (last two by convention).
        // cycles -> ns: cycles * 1e6 / sm_clock_khz. Denominator is wall_ns * n_threads
        // (total available compute-time across threads).
        if (cols.size() >= 2 && wall_ms > 0.0 && sm_clock_khz > 0) {
            std::uint64_t prop_total = 0, ana_total = 0;
            for (auto v : cols[cols.size() - 2].values) prop_total += v;
            for (auto v : cols[cols.size() - 1].values) ana_total += v;
            double ns_per_cycle = 1.0e6 / static_cast<double>(sm_clock_khz);
            double wall_ns_total = wall_ms * 1.0e6 * static_cast<double>(n_threads);
            double prop_pct = wall_ns_total > 0 ? 100.0 * prop_total * ns_per_cycle / wall_ns_total : 0.0;
            double ana_pct  = wall_ns_total > 0 ? 100.0 * ana_total  * ns_per_cycle / wall_ns_total : 0.0;
            std::printf("  (propagate %.1f%%, analyze %.1f%% of wall*threads at %d MHz)\n",
                prop_pct, ana_pct, sm_clock_khz / 1000);
        }

        std::size_t n_sat = 0, n_unsat = 0, n_undef = 0;
        for (int r : exit_reason) {
            if (r == VERDICT_SAT) n_sat += 1;
            else if (r == VERDICT_UNSAT) n_unsat += 1;
            else n_undef += 1;
        }
        std::printf("Exit reasons: SAT=%zu UNSAT=%zu UNDEF=%zu\n", n_sat, n_unsat, n_undef);
    }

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

    SolverConfig cfg = loadSolverConfig(
        args.configPath.c_str(),
        ConfigLoadOptions{ .quiet = args.quiet, .requirePresent = args.configPathExplicit }
    );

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

    DeviceVecFactory alloc;

    auto assignment = alloc.vec<LitVal>(arena_cap);
    auto decision_lit = alloc.vec<Lit>(arena_cap);
    auto phase = alloc.vec<LitVal>(arena_cap);
    auto activity = alloc.vec<float>(arena_cap, 0.0f);

    thrust::fill(assignment.begin(), assignment.end(), LitVal::U);
    thrust::fill(phase.begin(), phase.end(), LitVal::T);

    // Two-watched-literals arenas.
    // Bucket "lit_idx(L) = 2*(|L|-1) + (L>0 ? 0 : 1)" holds watchers of clauses watching L.
    // Per-thread bucket capacity = number of clauses containing that signed lit (a clause
    // can only watch lits it actually contains, so initial occurrence count is the upper
    // bound). Per-thread total watcher storage = total lit occurrences = literals_flat.size().

    std::size_t total_lit_occ = cnf.literals_flat.size();
    std::size_t n_lits_idx = 2 * cnf.n_vars;

    auto h_watch_offset = std::vector<std::uint32_t>(n_lits_idx + 1, 0);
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

    auto watch_offset = alloc.vec<std::uint32_t>(h_watch_offset);

    std::size_t watch_data_cap = n_threads_total * total_lit_occ;
    std::size_t watch_size_cap = n_threads_total * n_lits_idx;
    std::size_t watched_pos_cap = n_threads_total * 2 * cnf.n_clauses;

    auto watch_data = alloc.vec<Watcher>(watch_data_cap);
    auto watch_size = alloc.vec<std::uint32_t>(watch_size_cap);
    auto watched_pos = alloc.vec<std::uint32_t>(watched_pos_cap);
    auto trail = alloc.vec<Lit>(arena_cap);
    auto trail_lim = alloc.vec<std::uint32_t>(arena_cap);

    // --- CDCL arenas (per-var analysis metadata) ---

    auto reason = alloc.vec<int>(arena_cap);
    auto level = alloc.vec<int>(arena_cap);
    auto seen = alloc.vec<std::uint8_t>(arena_cap, std::uint8_t{ 0 });
    auto to_clear = alloc.vec<Var>(arena_cap);
    auto learn_buf = alloc.vec<Lit>(arena_cap);

    // --- Learned-clause storage caps ---

    std::uint32_t mlc = cfg.cdcl.maxLearnedClauses;
    std::uint32_t avg_clause_len = (total_lit_occ + cnf.n_clauses - 1) / cnf.n_clauses;

    std::uint32_t mll = cfg.cdcl.maxLearnedLits;
    if (mll == 0) {
        mll = mlc
            * std::max<std::uint32_t>(avg_clause_len, cfg.cdcl.mllAutoMinAvg)
            * cfg.cdcl.mllAutoRatioNum / cfg.cdcl.mllAutoRatioDen;
    }

    if (cnf.n_clauses + mlc > std::numeric_limits<decltype(mlc)>::max()) {
        std::fprintf(stderr, "n_clauses + cdcl.max_learned_clauses overflows\n");
        return 3;
    }

    // Learned-clause watcher arena.
    // Per-bucket capacity is occurrence-weighted: high-occurrence lits get more headroom
    // because learned clauses preferentially involve high-activity (hence high-occurrence)
    // vars. Plus a small floor so cold buckets aren't starved.
    auto h_learned_watch_offset = std::vector<std::uint32_t>(n_lits_idx + 1, 0);

    {
        std::size_t pad_floor = cfg.cdcl.learnedPadFloor;
        for (std::size_t b = 0; b < n_lits_idx; ++b) {
            std::size_t occ = h_watch_offset[b + 1] - h_watch_offset[b];
            std::size_t pad = (2 * mlc * occ + total_lit_occ - 1) / total_lit_occ + pad_floor;
            h_learned_watch_offset[b + 1] = h_learned_watch_offset[b] + pad;
        }
    }

    std::size_t total_learned_watcher_per_thread = h_learned_watch_offset[n_lits_idx];

    auto learned_watch_offset = alloc.vec<std::uint32_t>(h_learned_watch_offset);
    auto learned_watch_data = alloc.vec<Watcher>(n_threads_total * total_learned_watcher_per_thread);
    auto learned_watch_size = alloc.vec<std::uint32_t>(watch_size_cap, std::size_t{ 0 });

    auto learned_lits = alloc.vec<Lit>(n_threads_total * mll);
    auto learned_offsets = alloc.vec<std::uint32_t>(n_threads_total * (mlc + 1), std::size_t{ 0 });
    auto learned_lbd = alloc.vec<std::uint16_t>(n_threads_total * mlc);
    auto learned_activity = alloc.vec<float>(n_threads_total * mlc, 0.0f);

    // --- Stats arenas (per-thread scalar counters and timers) ---
    auto stat_decisions = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_conflicts = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_propagations = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_restarts = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_learned_added = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_learn_overflow_rejections = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_learned_evictions = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_learned_flushes = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_cycles_propagate = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_cycles_analyze = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_exit_reason = alloc.vec<int>(n_threads_total, VERDICT_UNDEF);

    if (!args.quiet) {
        std::printf("Arenas: ~%.2f MB device memory (lit_occ=%zu, threads=%zu, mlc=%u, mll=%u, learn_watchers/thread=%zu)\n",
            alloc.getAllocatedBytes() / (1024.0 * 1024.0),
            total_lit_occ,
            n_threads_total,
            mlc,
            mll,
            total_learned_watcher_per_thread
        );
    }

    auto terminate_flag = thrust::device_vector<int>(1, 0);
    auto winner_thread = thrust::device_vector<int>(1, -1);
    auto result_status = thrust::device_vector<int>(1, VERDICT_UNDEF);

    ArenaCtx arena{
        .assignment = vec_span(assignment),
        .decision_lit = vec_span(decision_lit),
        .phase = vec_span(phase),
        .activity = vec_span(activity),
        .trail = vec_span(trail),
        .trail_lim = vec_span(trail_lim),
        .twl = {
            .watch_data = vec_span(watch_data),
            .watch_size = vec_span(watch_size),
            .watched_pos = vec_span(watched_pos),
            .learned_watch_data = vec_span(learned_watch_data),
            .learned_watch_size = vec_span(learned_watch_size),
            .watch_offset = vec_cspan(watch_offset),
            .learned_watch_offset = vec_cspan(learned_watch_offset),
        },
        .cdcl = {
            .reason = vec_span(reason),
            .level = vec_span(level),
            .seen = vec_span(seen),
            .to_clear = vec_span(to_clear),
            .learn_buf = vec_span(learn_buf),
            .mlc = mlc,
            .mll = mll,
            .learned_lits = vec_span(learned_lits),
            .learned_offsets = vec_span(learned_offsets),
            .learned_lbd = vec_span(learned_lbd),
            .learned_activity = vec_span(learned_activity),
        },
        .stats = {
            .decisions = vec_span(stat_decisions),
            .conflicts = vec_span(stat_conflicts),
            .propagations = vec_span(stat_propagations),
            .restarts = vec_span(stat_restarts),
            .learned_added = vec_span(stat_learned_added),
            .learn_overflow_rejections = vec_span(stat_learn_overflow_rejections),
            .learned_evictions = vec_span(stat_learned_evictions),
            .learned_flushes = vec_span(stat_learned_flushes),
            .cycles_propagate = vec_span(stat_cycles_propagate),
            .cycles_analyze = vec_span(stat_cycles_analyze),
            .exit_reason = vec_span(stat_exit_reason),
        },
        .cfg = cfg,
    };

    auto t0 = std::chrono::steady_clock::now();

    if (args.mode == Mode::Portfolio) {
        portfolio_dpll << <args.blocks, args.threads >> > (
            flat.view(),
            static_cast<int>(n_threads_total),
            arena,
            raw_ptr(terminate_flag),
            raw_ptr(winner_thread),
            raw_ptr(result_status)
            );
    }
    else {
        std::size_t k = args.cubeVars;
        if (k > cnf.n_vars) {
            std::fprintf(stderr, "--cube-vars=%zu exceeds n_vars=%zu after preprocessing\n", k, cnf.n_vars);
            return 2;
        }

        auto h_cube_vars = pickTopKByOccurrence(cnf, k);
        auto cube_vars_dev = alloc.vec<Var>(h_cube_vars);

        std::size_t n_cubes = std::size_t{ 1 } << k;
        auto n_unsat_cubes = thrust::device_vector<int>(1, 0);

        if (!args.quiet) {
            std::printf("Mode: partition  cube_vars=%zu  cubes=%zu  vars=[", k, n_cubes);
            for (std::size_t i = 0; i < h_cube_vars.size(); ++i) {
                std::printf("%s%u", i == 0 ? "" : ",", h_cube_vars[i] + 1);
            }
            std::printf("]\n");
        }

        partition_dpll << <args.blocks, args.threads >> > (
            flat.view(),
            static_cast<int>(n_threads_total),
            static_cast<int>(n_cubes),
            cu::span<const Var>{ thrust::raw_pointer_cast(cube_vars_dev.data()), k },
            arena,
            raw_ptr(terminate_flag),
            raw_ptr(winner_thread),
            raw_ptr(result_status),
            raw_ptr(n_unsat_cubes)
            );
    }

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

        auto pull = [&](thrust::device_vector<std::uint64_t>& v) {
            std::vector<std::uint64_t> h(v.size());
            thrust::copy(v.begin(), v.end(), h.begin());
            return h;
        };

        std::vector<StatColumn> cols;
        cols.push_back({ "decisions",                 pull(stat_decisions),                 false });
        cols.push_back({ "conflicts",                 pull(stat_conflicts),                 false });
        cols.push_back({ "propagations",              pull(stat_propagations),              false });
        cols.push_back({ "restarts",                  pull(stat_restarts),                  false });
        cols.push_back({ "learned_added",             pull(stat_learned_added),             false });
        cols.push_back({ "learn_overflow_rejections", pull(stat_learn_overflow_rejections), true  });
        cols.push_back({ "learned_evictions",         pull(stat_learned_evictions),         true  });
        cols.push_back({ "learned_flushes",           pull(stat_learned_flushes),           true  });
        cols.push_back({ "cycles_propagate",          pull(stat_cycles_propagate),          false });
        cols.push_back({ "cycles_analyze",            pull(stat_cycles_analyze),            false });

        std::vector<int> h_exit_reason(stat_exit_reason.size());
        thrust::copy(stat_exit_reason.begin(), stat_exit_reason.end(), h_exit_reason.begin());

        int sm_clock_khz = 0;
        cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, 0);

        print_stats_summary(n_threads_total, cols, h_exit_reason, ms, sm_clock_khz);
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

    if (cfg.cdcl.maxConflicts != 0) {
        std::printf("INDETERMINATE\n");
        return 0;
    }

    std::fprintf(stderr, "UNDEF — no thread terminated and no conflict budget was set\n");
    return 5;
}
