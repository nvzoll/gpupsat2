#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/span>

#include "formula.cuh"
#include "lit.cuh"

// Watcher list entry. blocker_lit is a non-falsified lit in the clause used as
// a fast-path: if it's already true, we know the clause is satisfied without
// touching the clause's literals at all.
//
// clause_idx is kept as `int` for compact storage (8-byte struct); it implicitly
// promotes to size_t at indexing sites.
struct Watcher {
    int clause_idx;
    Lit blocker_lit;
};

// Per-thread arena pointers (raw, into thrust::device_vector storage owned by main()).
//
// Strides per thread:
//   assignment, branched, phase:                                      n_vars
//   decision_lit, var_order, trail, trail_lim:                        n_vars
//   watch_size:                                                       2 * n_vars
//   watched_pos:                                                      2 * n_clauses
//   watch_data:                                                       total_lit_occurrences
//
// watch_offset is shared (read-only) across all threads — sized 2 * n_vars + 1.
// trail_size and prop_head live in kernel-local size_t scalars; no global slot needed.
struct ArenaCtx {
    LitVal* assignment; // U / F / T
    Lit* decision_lit; // decision literal at each level (var + sign)
    uint8_t* branched; // 0/1 flag per decision level
    LitVal* phase; // saved polarity per var (phase saving — last F/T before unassign)
    const std::size_t* var_order; // permutation of var indices

    // Two-watched-literals state (per thread):
    Watcher* watch_data; // total_lit_occurrences entries per thread
    std::size_t* watch_size; // 2 * n_vars entries per thread
    std::size_t* watched_pos; // 2 * n_clauses entries per thread (slot 0/1 per clause)
    Lit* trail; // n_vars entries per thread (Minisat-encoded lits)
    std::size_t* trail_lim; // n_vars entries per thread (trail position per dl)

    // Shared, read-only across all threads:
    const std::size_t* watch_offset; // 2 * n_vars + 1 entries (prefix-sum of bucket capacities)
};

// Per-thread slice of an ArenaCtx. Each span is already offset to this thread's
// region; watch_offset is the one shared, read-only span.
struct ThreadView {
    cuda::std::span<LitVal> assign;
    cuda::std::span<Lit> decision_lit;
    cuda::std::span<uint8_t> branched;
    cuda::std::span<LitVal> phase;
    cuda::std::span<const std::size_t> var_order;
    cuda::std::span<Lit> trail;
    cuda::std::span<std::size_t> trail_lim;
    cuda::std::span<Watcher> watch_data;
    cuda::std::span<std::size_t> watch_size;
    cuda::std::span<std::size_t> watched_pos;
    cuda::std::span<const std::size_t> watch_offset;

    DEVICE ThreadView(FlatFormulaView f, ArenaCtx const& a, int tid)
    {
        auto t = static_cast<std::ptrdiff_t>(tid);
        auto v_off = t * static_cast<std::ptrdiff_t>(f.n_vars);
        auto b_off = t * 2 * static_cast<std::ptrdiff_t>(f.n_vars);
        auto p_off = t * 2 * static_cast<std::ptrdiff_t>(f.n_clauses);
        auto total_lit_occ = static_cast<std::ptrdiff_t>(a.watch_offset[2 * f.n_vars]);
        auto w_off = t * total_lit_occ;

        assign = cuda::std::span<LitVal>{ a.assignment + v_off, f.n_vars };
        decision_lit = cuda::std::span<Lit>{ a.decision_lit + v_off, f.n_vars };
        branched = cuda::std::span<uint8_t>{ a.branched + v_off, f.n_vars };
        phase = cuda::std::span<LitVal>{ a.phase + v_off, f.n_vars };

        var_order = cuda::std::span<const std::size_t>{ a.var_order + v_off, f.n_vars };

        trail = cuda::std::span<Lit>{ a.trail + v_off, f.n_vars };
        trail_lim = cuda::std::span<std::size_t>{ a.trail_lim + v_off, f.n_vars };

        watch_data = cuda::std::span<Watcher>{ a.watch_data + w_off, static_cast<std::size_t>(total_lit_occ) };
        watch_size = cuda::std::span<std::size_t>{ a.watch_size + b_off, 2 * f.n_vars };
        watched_pos = cuda::std::span<std::size_t>{ a.watched_pos + p_off, 2 * f.n_clauses };
        watch_offset = cuda::std::span<const std::size_t>{ a.watch_offset, 2 * f.n_vars + 1 };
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
