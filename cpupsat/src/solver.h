#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

#include "config.h"
#include "formula.h"
#include "lit.h"

// Watcher list entry. blocker_lit is a non-falsified lit in the clause used as
// a fast-path: if it's already true, we know the clause is satisfied without
// touching the clause's literals at all.
//
// clause_idx is kept as `int` for compact storage; it implicitly
// promotes to size_t at indexing sites. clause_idx in [0, n_clauses_orig) refers
// to the original formula; clause_idx >= n_clauses_orig refers to learned clauses
// at offset (clause_idx - n_clauses_orig) within the per-thread learned arena.
struct Watcher {
    int clause_idx;
    Lit blocker_lit;
};

constexpr int REASON_DECISION = -1;
constexpr int REASON_ASSUMPTION = -2;

struct ArenaCtx {
    std::span<LitVal> assignment;
    std::span<Lit> decision_lit;
    std::span<LitVal> phase;
    std::span<float> activity;
    std::span<Lit> trail;
    std::span<std::uint32_t> trail_lim;

    struct Twl {
        std::span<Watcher> watch_data;
        std::span<std::uint32_t> watch_size;
        std::span<std::uint32_t> watched_pos;

        // Separate from watch_data so flush on overflow is just zeroing
        // learned_watch_size + learned_count.
        std::span<Watcher> learned_watch_data;
        std::span<std::uint32_t> learned_watch_size;

        // Shared, read-only across all threads. Each sized 2 * n_vars + 1.
        std::span<const std::uint32_t> watch_offset;
        std::span<const std::uint32_t> learned_watch_offset;
    } twl;

    struct Cdcl {
        std::span<int> reason;        // REASON_DECISION (-1) for decisions / level-0
        std::span<int> level;         // meaningful when assign[v] != U
        std::span<std::uint8_t> seen; // cleared via watermark `to_clear`
        std::span<Var> to_clear;      // watermarked stack of vars flagged in `seen`
        std::span<Lit> learn_buf;     // scratch buffer for the learned clause

        std::uint32_t mlc; // max learned clauses per thread
        std::uint32_t mll; // max learned lits per thread

        std::span<Lit> learned_lits;
        std::span<std::uint32_t> learned_offsets;
        std::span<std::uint16_t> learned_lbd;
        std::span<float> learned_activity;
    } cdcl;

    // Per-thread runtime counters and phase timers. Each span has length
    // n_threads_total; ThreadView slices to a length-1 span per thread.
    // Single-writer (thread-local), no atomics needed.
    struct Stats {
        std::span<std::uint64_t> decisions;
        std::span<std::uint64_t> conflicts;
        std::span<std::uint64_t> propagations;
        std::span<std::uint64_t> restarts;
        std::span<std::uint64_t> learned_added;
        std::span<std::uint64_t> learn_overflow_rejections;
        std::span<std::uint64_t> learned_evictions;
        std::span<std::uint64_t> learned_flushes;
        std::span<std::uint64_t> ns_propagate;
        std::span<std::uint64_t> ns_analyze;
        std::span<int> exit_reason; // VERDICT_SAT / VERDICT_UNSAT / VERDICT_UNDEF
    } stats;

    SolverConfig cfg;
};

struct ThreadView : ArenaCtx {
    template <typename T, typename Sz>
    static auto slice(std::span<T> global, std::ptrdiff_t i, Sz per_thread_n) -> std::span<T> {
        using size_type = typename std::span<T>::size_type;

        assert(i >= 0);

        auto count = static_cast<size_type>(per_thread_n);
        auto idx = static_cast<size_type>(i);

        assert(count <= global.size());
        assert(idx <= (global.size() - count) / count);

        return global.subspan(idx * count, count);
    }

    explicit ThreadView(FlatFormulaView f, ArenaCtx const& a, int tid) {
        auto t = static_cast<std::ptrdiff_t>(tid);

        auto total_lit_occ = a.twl.watch_offset[2 * f.n_vars];
        auto total_learned_occ = a.twl.learned_watch_offset[2 * f.n_vars];

        auto mlc = a.cdcl.mlc;
        auto mll = a.cdcl.mll;

        assignment = slice(a.assignment, t, f.n_vars);
        decision_lit = slice(a.decision_lit, t, f.n_vars);
        phase = slice(a.phase, t, f.n_vars);
        activity = slice(a.activity, t, f.n_vars);
        trail = slice(a.trail, t, f.n_vars);
        trail_lim = slice(a.trail_lim, t, f.n_vars);

        twl.watch_data = slice(a.twl.watch_data, t, total_lit_occ);
        twl.watch_size = slice(a.twl.watch_size, t, 2 * f.n_vars);
        twl.watched_pos = slice(a.twl.watched_pos, t, 2 * f.n_clauses);
        twl.learned_watch_data = slice(a.twl.learned_watch_data, t, total_learned_occ);
        twl.learned_watch_size = slice(a.twl.learned_watch_size, t, 2 * f.n_vars);
        twl.watch_offset = a.twl.watch_offset;
        twl.learned_watch_offset = a.twl.learned_watch_offset;

        cdcl.reason = slice(a.cdcl.reason, t, f.n_vars);
        cdcl.level = slice(a.cdcl.level, t, f.n_vars);
        cdcl.seen = slice(a.cdcl.seen, t, f.n_vars);
        cdcl.to_clear = slice(a.cdcl.to_clear, t, f.n_vars);
        cdcl.learn_buf = slice(a.cdcl.learn_buf, t, f.n_vars);

        cdcl.mlc = mlc;
        cdcl.mll = mll;

        cdcl.learned_lits = slice(a.cdcl.learned_lits, t, mll);
        cdcl.learned_offsets = slice(a.cdcl.learned_offsets, t, mlc + 1);
        cdcl.learned_lbd = slice(a.cdcl.learned_lbd, t, mlc);
        cdcl.learned_activity = slice(a.cdcl.learned_activity, t, mlc);

        stats.decisions = slice(a.stats.decisions, t, 1);
        stats.conflicts = slice(a.stats.conflicts, t, 1);
        stats.propagations = slice(a.stats.propagations, t, 1);
        stats.restarts = slice(a.stats.restarts, t, 1);
        stats.learned_added = slice(a.stats.learned_added, t, 1);
        stats.learn_overflow_rejections = slice(a.stats.learn_overflow_rejections, t, 1);
        stats.learned_evictions = slice(a.stats.learned_evictions, t, 1);
        stats.learned_flushes = slice(a.stats.learned_flushes, t, 1);
        stats.ns_propagate = slice(a.stats.ns_propagate, t, 1);
        stats.ns_analyze = slice(a.stats.ns_analyze, t, 1);
        stats.exit_reason = slice(a.stats.exit_reason, t, 1);

        cfg = a.cfg;
    }
};

enum class BcpResult : int { OK, CONFLICT };

// Verdict codes written into result_status[0].
constexpr int VERDICT_SAT = 0;
constexpr int VERDICT_UNSAT = 1;
constexpr int VERDICT_UNDEF = 2;

// One CDCL run on arena slice `tid` (also the RNG identity). Caller provides the
// worker dispatch loop in run_portfolio.
void portfolio_dpll(
    int tid,
    FlatFormulaView formula,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status);

// One cube-and-conquer search step. `worker_id` indexes the arena slice (and is
// also the slot stats are written into); `cube_idx` in [0, n_cubes) selects the
// binary cube assignment over `cube_vars`. SAT in any cube wins immediately;
// UNSAT in a cube only counts toward global UNSAT once every cube has been
// ruled out.
void partition_dpll(
    int worker_id,
    int cube_idx,
    FlatFormulaView formula,
    int n_cubes,
    std::span<const Var> cube_vars,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status,
    int* n_unsat_cubes);

// Portfolio dispatcher: spawns up to n_workers std::jthreads, each pulling tid
// from an atomic cursor over [0, n_threads). Stops early when terminate_flag is
// set.
void run_portfolio(
    FlatFormulaView formula,
    int n_threads,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status,
    int n_workers);

// Partition dispatcher: spawns n_threads std::jthreads, each owning a fixed
// arena slice (worker_id == its index). Workers share an atomic cube cursor
// over [0, n_cubes) and process cubes sequentially on their slice; stops early
// when terminate_flag is set.
void run_partition(
    FlatFormulaView formula,
    int n_threads,
    int n_cubes,
    std::span<const Var> cube_vars,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status,
    int* n_unsat_cubes);
