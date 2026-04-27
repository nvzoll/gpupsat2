#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/span>

#include "formula.cuh"
#include "lit.cuh"

namespace cu = cuda::std;

// Watcher list entry. blocker_lit is a non-falsified lit in the clause used as
// a fast-path: if it's already true, we know the clause is satisfied without
// touching the clause's literals at all.
//
// clause_idx is kept as `int` for compact storage (8-byte struct); it implicitly
// promotes to size_t at indexing sites. clause_idx in [0, n_clauses_orig) refers
// to the original formula; clause_idx >= n_clauses_orig refers to learned clauses
// at offset (clause_idx - n_clauses_orig) within the per-thread learned arena.
struct Watcher {
    int clause_idx;
    Lit blocker_lit;
};

// Sentinel reason for trail entries that don't have a propagating clause:
// decisions, and unit-clause facts at level 0 (whose conflict analysis terminates
// on the level==0 check anyway).
constexpr int REASON_DECISION = -1;

// Per-thread arena pointers (raw, into thrust::device_vector storage owned by main()).
//
// twl.watch_offset and twl.learned_watch_offset are shared (read-only) across all threads,
// each sized 2 * n_vars + 1. trail_size, prop_head, dl, var_inc, learned_count live
// in kernel-local scalars; no global slots needed.
struct ArenaCtx {
    // Core search state (per thread).
    LitVal* assignment;     // U / F / T
    Lit* decision_lit;      // decision literal at each level (var + sign)
    LitVal* phase;          // saved polarity per var (phase saving)
    float* activity;        // VSIDS activity score per var
    Lit* trail;             // Minisat-encoded lits, in assignment order
    std::size_t* trail_lim; // trail position at the start of each decision level

    // Two-watched-literals state (original + learned arenas).
    struct Twl {
        // Original-clause watcher arena (per thread).
        Watcher* watch_data;
        std::size_t* watch_size;
        std::size_t* watched_pos;

        // Learned-clause watcher arena (per thread). Separate so flush on
        // overflow is just zeroing learned_watch_size + learned_count.
        Watcher* learned_watch_data;
        std::size_t* learned_watch_size;

        // Shared, read-only across all threads.
        const std::size_t* watch_offset;         // 2 * n_vars + 1
        const std::size_t* learned_watch_offset; // 2 * n_vars + 1
    } twl;

    // CDCL conflict-analysis + learned-clause storage.
    struct Cdcl {
        // Per-var analysis metadata.
        int* reason;           // n_vars; REASON_DECISION (-1) for decisions / level-0
        int* level;            // n_vars; meaningful when assign[v] != U
        std::uint8_t* seen;    // n_vars; cleared via watermark `to_clear`
        Var* to_clear;         // n_vars; watermarked stack of vars flagged in `seen`
        Lit* learn_buf;        // n_vars; scratch buffer for the learned clause

        // Learned-clause storage caps (per thread).
        std::size_t mlc;               // max learned clauses per thread
        std::size_t mll;               // max learned lits per thread

        // Learned-clause storage.
        Lit* learned_lits;             // mll
        std::size_t* learned_offsets;  // mlc + 1; offsets[i+1] - offsets[i] = lits in learned clause i
        std::uint16_t* learned_lbd;    // mlc; LBD per learned clause (recorded, unused this PR)
        float* learned_activity;       // mlc; clause activity (recorded, unused this PR)
    } cdcl;
};

// Per-thread slice of an ArenaCtx. Each cu::span is already offset to this thread's
// region; watch_offset / learned_watch_offset are the shared, read-only spans.
struct ThreadView {
    cu::span<LitVal> assign;
    cu::span<Lit> decision_lit;
    cu::span<LitVal> phase;
    cu::span<float> activity;
    cu::span<Lit> trail;
    cu::span<std::size_t> trail_lim;

    struct Twl {
        cu::span<Watcher> watch_data;
        cu::span<std::size_t> watch_size;
        cu::span<std::size_t> watched_pos;

        cu::span<Watcher> learned_watch_data;
        cu::span<std::size_t> learned_watch_size;

        cu::span<const std::size_t> watch_offset;
        cu::span<const std::size_t> learned_watch_offset;
    } twl;

    struct Cdcl {
        cu::span<int> reason;
        cu::span<int> level;
        cu::span<std::uint8_t> seen;
        cu::span<Var> to_clear;
        cu::span<Lit> learn_buf;

        cu::span<Lit> learned_lits;
        cu::span<std::size_t> learned_offsets;
        cu::span<std::uint16_t> learned_lbd;
        cu::span<float> learned_activity;
    } cdcl;

    DEVICE ThreadView(FlatFormulaView f, ArenaCtx const& a, int tid)
    {
        auto t = static_cast<std::ptrdiff_t>(tid);
        auto v_off = t * static_cast<std::ptrdiff_t>(f.n_vars);
        auto b_off = t * 2 * static_cast<std::ptrdiff_t>(f.n_vars);
        auto p_off = t * 2 * static_cast<std::ptrdiff_t>(f.n_clauses);
        auto total_lit_occ = static_cast<std::ptrdiff_t>(a.twl.watch_offset[2 * f.n_vars]);
        auto total_learned_occ = static_cast<std::ptrdiff_t>(a.twl.learned_watch_offset[2 * f.n_vars]);
        auto w_off = t * total_lit_occ;
        auto lw_off = t * total_learned_occ;
        auto mlc = static_cast<std::ptrdiff_t>(a.cdcl.mlc);
        auto mll = static_cast<std::ptrdiff_t>(a.cdcl.mll);
        auto ll_off = t * mll;
        auto lo_off = t * (mlc + 1);
        auto la_off = t * mlc;

        assign = cu::span<LitVal>{ a.assignment + v_off, f.n_vars };
        decision_lit = cu::span<Lit>{ a.decision_lit + v_off, f.n_vars };
        phase = cu::span<LitVal>{ a.phase + v_off, f.n_vars };
        activity = cu::span<float>{ a.activity + v_off, f.n_vars };
        trail = cu::span<Lit>{ a.trail + v_off, f.n_vars };
        trail_lim = cu::span<std::size_t>{ a.trail_lim + v_off, f.n_vars };

        twl.watch_data = cu::span<Watcher>{ a.twl.watch_data + w_off, static_cast<std::size_t>(total_lit_occ) };
        twl.watch_size = cu::span<std::size_t>{ a.twl.watch_size + b_off, 2 * f.n_vars };
        twl.watched_pos = cu::span<std::size_t>{ a.twl.watched_pos + p_off, 2 * f.n_clauses };
        twl.learned_watch_data = cu::span<Watcher>{ a.twl.learned_watch_data + lw_off, static_cast<std::size_t>(total_learned_occ) };
        twl.learned_watch_size = cu::span<std::size_t>{ a.twl.learned_watch_size + b_off, 2 * f.n_vars };
        twl.watch_offset = cu::span<const std::size_t>{ a.twl.watch_offset, 2 * f.n_vars + 1 };
        twl.learned_watch_offset = cu::span<const std::size_t>{ a.twl.learned_watch_offset, 2 * f.n_vars + 1 };

        cdcl.reason = cu::span<int>{ a.cdcl.reason + v_off, f.n_vars };
        cdcl.level = cu::span<int>{ a.cdcl.level + v_off, f.n_vars };
        cdcl.seen = cu::span<std::uint8_t>{ a.cdcl.seen + v_off, f.n_vars };
        cdcl.to_clear = cu::span<Var>{ a.cdcl.to_clear + v_off, f.n_vars };
        cdcl.learn_buf = cu::span<Lit>{ a.cdcl.learn_buf + v_off, f.n_vars };

        cdcl.learned_lits = cu::span<Lit>{ a.cdcl.learned_lits + ll_off, a.cdcl.mll };
        cdcl.learned_offsets = cu::span<std::size_t>{ a.cdcl.learned_offsets + lo_off, a.cdcl.mlc + 1 };
        cdcl.learned_lbd = cu::span<std::uint16_t>{ a.cdcl.learned_lbd + la_off, a.cdcl.mlc };
        cdcl.learned_activity = cu::span<float>{ a.cdcl.learned_activity + la_off, a.cdcl.mlc };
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
