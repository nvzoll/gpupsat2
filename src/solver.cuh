#pragma once

#include <cuda/std/cassert>
#include <cstddef>
#include <cstdint>

#include <cuda/std/span>
#include <thrust/device_vector.h>

#include "formula.cuh"
#include "lit.cuh"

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

struct ArenaCtx {
    cu::span<LitVal>        assignment;
    cu::span<Lit>           decision_lit;
    cu::span<LitVal>        phase;
    cu::span<float>         activity;
    cu::span<Lit>           trail;
    cu::span<std::uint32_t> trail_lim;

    struct Twl {
        cu::span<Watcher>       watch_data;
        cu::span<std::uint32_t> watch_size;
        cu::span<std::uint32_t> watched_pos;

        // Separate from watch_data so flush on overflow is just zeroing
        // learned_watch_size + learned_count.
        cu::span<Watcher>       learned_watch_data;
        cu::span<std::uint32_t> learned_watch_size;

        // Shared, read-only across all threads. Each sized 2 * n_vars + 1.
        cu::span<const std::uint32_t> watch_offset;
        cu::span<const std::uint32_t> learned_watch_offset;
    } twl;

    struct Cdcl {
        cu::span<int>          reason;     // REASON_DECISION (-1) for decisions / level-0
        cu::span<int>          level;      // meaningful when assign[v] != U
        cu::span<std::uint8_t> seen;       // cleared via watermark `to_clear`
        cu::span<Var>          to_clear;   // watermarked stack of vars flagged in `seen`
        cu::span<Lit>          learn_buf;  // scratch buffer for the learned clause

        std::uint32_t mlc;                 // max learned clauses per thread
        std::uint32_t mll;                 // max learned lits per thread

        cu::span<Lit>           learned_lits;      // n_threads_total * mll
        cu::span<std::uint32_t> learned_offsets;   // n_threads_total * (mlc + 1)
        cu::span<std::uint16_t> learned_lbd;       // n_threads_total * mlc
        cu::span<float>         learned_activity;  // n_threads_total * mlc
    } cdcl;
};

struct ThreadView {
    cu::span<LitVal> assign;
    cu::span<Lit> decision_lit;
    cu::span<LitVal> phase;
    cu::span<float> activity;
    cu::span<Lit> trail;
    cu::span<std::uint32_t> trail_lim;

    struct Twl {
        cu::span<Watcher> watch_data;
        cu::span<std::uint32_t> watch_size;
        cu::span<std::uint32_t> watched_pos;

        cu::span<Watcher> learned_watch_data;
        cu::span<std::uint32_t> learned_watch_size;

        cu::span<const std::uint32_t> watch_offset;
        cu::span<const std::uint32_t> learned_watch_offset;
    } twl;

    struct Cdcl {
        cu::span<int> reason;
        cu::span<int> level;
        cu::span<std::uint8_t> seen;
        cu::span<Var> to_clear;
        cu::span<Lit> learn_buf;

        cu::span<Lit> learned_lits;
        cu::span<std::uint32_t> learned_offsets;
        cu::span<std::uint16_t> learned_lbd;
        cu::span<float> learned_activity;
    } cdcl;

    template<typename T, typename Sz>
    DEVICE static auto slice(cu::span<T> global, std::ptrdiff_t i, Sz per_thread_n) -> cu::span<T> {
        auto n = static_cast<std::ptrdiff_t>(per_thread_n);

        assert(i * n + n <= static_cast<std::ptrdiff_t>(global.size()));

        return cu::span<T>{ global.data() + i * n, per_thread_n };
    }

    DEVICE ThreadView(FlatFormulaView f, ArenaCtx const& a, int tid)
    {
        auto t = static_cast<std::ptrdiff_t>(tid);
        auto total_lit_occ = a.twl.watch_offset[2 * f.n_vars];
        auto total_learned_occ = a.twl.learned_watch_offset[2 * f.n_vars];
        auto mlc = a.cdcl.mlc;
        auto mll = a.cdcl.mll;

        assign = slice(a.assignment, t, f.n_vars);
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

        cdcl.learned_lits = slice(a.cdcl.learned_lits, t, mll);
        cdcl.learned_offsets = slice(a.cdcl.learned_offsets, t, mlc + 1);
        cdcl.learned_lbd = slice(a.cdcl.learned_lbd, t, mlc);
        cdcl.learned_activity = slice(a.cdcl.learned_activity, t, mlc);
    }
};

enum class BcpResult : int { OK, CONFLICT };

// Verdict codes written into result_status[0].
constexpr int VERDICT_SAT = 0;
constexpr int VERDICT_UNSAT = 1;
constexpr int VERDICT_UNDEF = 2;

GLOBAL
void portfolio_dpll(
    FlatFormulaView formula,
    int n_threads,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status
);
