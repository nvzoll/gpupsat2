#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cnf.h"
#include "config.h"
#include "formula.h"
#include "partition.h"
#include "solver.h"

namespace {
    template <typename T>
    auto vec_span(std::vector<T>& v) -> std::span<T> {
        return { v.data(), v.size() };
    }

    template <typename T>
    auto vec_cspan(std::vector<T> const& v) -> std::span<const T> {
        return { v.data(), v.size() };
    }

    class HostVecFactory {
    public:
        template<typename T>
        auto vec(std::size_t n) -> std::vector<T> {
            m_bytes += sizeof(T) * n;
            return std::vector<T>(n);
        }

        template<typename T>
        auto vec(std::size_t n, T const& fill) -> std::vector<T> {
            m_bytes += sizeof(T) * n;
            return std::vector<T>(n, fill);
        }

        template<typename T>
        auto vec(std::vector<T> const& src) -> std::vector<T> {
            m_bytes += sizeof(T) * src.size();
            return src;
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

        std::size_t threads = 32;
        bool threadsExplicit = false;

        Mode mode = Mode::Portfolio;
        std::size_t cubeVars = 0;
        bool cubeVarsExplicit = false;

        std::size_t workers = 0; // 0 -> auto = hardware_concurrency()
        bool workersExplicit = false;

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
                else if (a == "-t" || a == "--threads") {
                    threads = std::atoi(key_val(a).data());
                    threadsExplicit = true;
                }
                else if (a == "-w" || a == "--workers") {
                    workers = static_cast<std::size_t>(std::atoi(key_val(a).data()));
                    workersExplicit = true;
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
                    std::printf("cpupsat: CDCL on CPU\n"
                        "  -i, --input <file>           DIMACS CNF file (required)\n"
                        "  -t, --threads N              work-items / arena slices (default 32 portfolio, hardware_concurrency partition)\n"
                        "  -w, --workers N              concurrent OS threads (default = hardware_concurrency())\n"
                        "  -m, --mode portfolio|partition  dispatch mode (default portfolio)\n"
                        "      --cube-vars K            partition mode: cube vars (1..30); cubes = 2^K, distributed across -t arenas\n"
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

            if (threads < 1) {
                std::fprintf(stderr, "threads must be >= 1\n");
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
                // -t in partition mode caps the arena count (and hence concurrency); the
                // 2^cube_vars cubes are distributed across the arenas via an atomic cursor.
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

    void print_stats_summary(std::size_t n_threads, std::vector<StatColumn> const& cols, std::vector<int> const& exit_reason, double wall_ms)
    {
        std::printf("Stats (across %zu work-item%s):\n", n_threads, n_threads == 1 ? "" : "s");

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

        // Wallclock pct for the two ns timers (last two by convention). The
        // denominator is wall_ns * n_threads (total available compute-time).
        // With a worker pool, only n_workers run concurrently — but each
        // work-item's ns column captures its own wall time, so the natural
        // denominator is still wall_ns * n_threads.
        if (cols.size() >= 2 && wall_ms > 0.0) {
            std::uint64_t prop_total = 0, ana_total = 0;
            for (auto v : cols[cols.size() - 2].values) prop_total += v;
            for (auto v : cols[cols.size() - 1].values) ana_total += v;
            double wall_ns_total = wall_ms * 1.0e6 * static_cast<double>(n_threads);
            double prop_pct = wall_ns_total > 0 ? 100.0 * static_cast<double>(prop_total) / wall_ns_total : 0.0;
            double ana_pct  = wall_ns_total > 0 ? 100.0 * static_cast<double>(ana_total)  / wall_ns_total : 0.0;
            std::printf("  (propagate %.1f%%, analyze %.1f%% of wall*work-items)\n",
                prop_pct, ana_pct);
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

} // namespace

int main(int argc, const char* argv[])
{
    Args args({ argv, argv + static_cast<std::ptrdiff_t>(argc) });

    SolverConfig cfg = loadSolverConfig(
        args.configPath.c_str(),
        ConfigLoadOptions{ .quiet = args.quiet, .requirePresent = args.configPathExplicit }
    );

    ParsedCnf cnf(args.input);

    // Resolve worker count (clamped to 1 minimum, no upper bound enforced beyond
    // the warning below).
    std::size_t n_workers = args.workers;
    if (!args.workersExplicit || n_workers == 0) {
        n_workers = std::thread::hardware_concurrency();
        if (n_workers == 0) {
            n_workers = 1;
        }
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

    // Partition mode: validate and pick cube vars up front so n_threads_total can
    // be capped to min(-t, 2^cube_vars) — we never need more arenas than cubes.
    std::vector<Var> h_cube_vars;
    std::size_t n_cubes = 0;
    if (args.mode == Mode::Partition) {
        std::size_t k = args.cubeVars;
        if (k > cnf.n_vars) {
            std::fprintf(stderr, "--cube-vars=%zu exceeds n_vars=%zu after preprocessing\n", k, cnf.n_vars);
            return 2;
        }
        h_cube_vars = pickTopKByOccurrence(cnf, k);
        n_cubes = std::size_t{ 1 } << k;
    }

    // Arena slices = work-items. In partition mode, distribute 2^k cubes across
    // -t arenas via an atomic cursor; default to hardware_concurrency() when -t
    // wasn't explicitly set (so we stop allocating 2^k slices for large k).
    std::size_t n_threads_total;
    if (args.mode == Mode::Partition) {
        std::size_t requested = args.threadsExplicit ? args.threads : n_workers;
        n_threads_total = std::min(requested, n_cubes);
    } else {
        n_threads_total = args.threads;
    }
    std::size_t arena_cap = n_threads_total * cnf.n_vars;

    if (args.workersExplicit && n_workers > n_threads_total && !args.quiet) {
        std::fprintf(stderr, "warning: --workers=%zu exceeds work-item count %zu; capping to %zu\n",
            n_workers, n_threads_total, n_threads_total);
    }
    if (n_workers > n_threads_total) {
        n_workers = n_threads_total;
    }

    if (!args.quiet) {
        if (args.mode == Mode::Partition) {
            std::printf("Input: %s  vars=%zu  clauses=%zu  threads=%zu  workers=%zu  cubes=%zu\n",
                args.input.data(), cnf.n_vars, cnf.n_clauses, n_threads_total, n_workers, n_cubes);
        } else {
            std::printf("Input: %s  vars=%zu  clauses=%zu  threads=%zu  workers=%zu\n",
                args.input.data(), cnf.n_vars, cnf.n_clauses, n_threads_total, n_workers);
        }
    }

    HostVecFactory alloc;

    auto assignment = alloc.vec<LitVal>(arena_cap, LitVal::U);
    auto decision_lit = alloc.vec<Lit>(arena_cap);
    auto phase = alloc.vec<LitVal>(arena_cap, LitVal::T);
    auto activity = alloc.vec<float>(arena_cap, 0.0f);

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
    auto learned_watch_size = alloc.vec<std::uint32_t>(watch_size_cap, std::uint32_t{ 0 });

    auto learned_lits = alloc.vec<Lit>(n_threads_total * mll);
    auto learned_offsets = alloc.vec<std::uint32_t>(n_threads_total * (mlc + 1), std::uint32_t{ 0 });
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
    auto stat_ns_propagate = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_ns_analyze = alloc.vec<std::uint64_t>(n_threads_total, std::uint64_t{ 0 });
    auto stat_exit_reason = alloc.vec<int>(n_threads_total, VERDICT_UNDEF);

    if (!args.quiet) {
        std::printf("Arenas: ~%.2f MB host memory (lit_occ=%zu, work-items=%zu, mlc=%u, mll=%u, learn_watchers/thread=%zu)\n",
            alloc.getAllocatedBytes() / (1024.0 * 1024.0),
            total_lit_occ,
            n_threads_total,
            mlc,
            mll,
            total_learned_watcher_per_thread
        );
    }

    int terminate_flag = 0;
    int winner_thread = -1;
    int result_status = VERDICT_UNDEF;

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
            .ns_propagate = vec_span(stat_ns_propagate),
            .ns_analyze = vec_span(stat_ns_analyze),
            .exit_reason = vec_span(stat_exit_reason),
        },
        .cfg = cfg,
    };

    auto t0 = std::chrono::steady_clock::now();

    if (args.mode == Mode::Portfolio) {
        run_portfolio(
            flat.view(),
            static_cast<int>(n_threads_total),
            arena,
            &terminate_flag,
            &winner_thread,
            &result_status,
            static_cast<int>(n_workers)
        );
    }
    else {
        int n_unsat_cubes = 0;

        if (!args.quiet) {
            std::printf("Mode: partition  cube_vars=%zu  cubes=%zu  vars=[",
                args.cubeVars, n_cubes);
            for (std::size_t i = 0; i < h_cube_vars.size(); ++i) {
                std::printf("%s%u", i == 0 ? "" : ",", h_cube_vars[i] + 1);
            }
            std::printf("]\n");
        }

        run_partition(
            flat.view(),
            static_cast<int>(n_threads_total),
            static_cast<int>(n_cubes),
            std::span<const Var>{ h_cube_vars.data(), args.cubeVars },
            arena,
            &terminate_flag,
            &winner_thread,
            &result_status,
            &n_unsat_cubes
        );
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!args.quiet) {
        std::printf("Solved in %.2f ms (winner=work-item %d)\n", ms, winner_thread);

        std::vector<StatColumn> cols;
        cols.push_back({ "decisions",                 stat_decisions,                 false });
        cols.push_back({ "conflicts",                 stat_conflicts,                 false });
        cols.push_back({ "propagations",              stat_propagations,              false });
        cols.push_back({ "restarts",                  stat_restarts,                  false });
        cols.push_back({ "learned_added",             stat_learned_added,             false });
        cols.push_back({ "learn_overflow_rejections", stat_learn_overflow_rejections, true  });
        cols.push_back({ "learned_evictions",         stat_learned_evictions,         true  });
        cols.push_back({ "learned_flushes",           stat_learned_flushes,           true  });
        cols.push_back({ "ns_propagate",              stat_ns_propagate,              false });
        cols.push_back({ "ns_analyze",                stat_ns_analyze,                false });

        print_stats_summary(n_threads_total, cols, stat_exit_reason, ms);
    }

    if (result_status == VERDICT_UNSAT) {
        std::printf("UNSATISFIABLE\n");
        return 0;
    }

    if (result_status == VERDICT_SAT) {
        std::printf("SATISFIABLE\n");
        std::vector<LitVal> h_assign(cnf.n_vars);

        std::copy(
            assignment.begin() + static_cast<size_t>(winner_thread) * cnf.n_vars,
            assignment.begin() + static_cast<size_t>(winner_thread + 1) * cnf.n_vars,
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

    std::fprintf(stderr, "UNDEF — no work-item terminated and no conflict budget was set\n");
    return 5;
}
