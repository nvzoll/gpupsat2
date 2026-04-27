#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/span>

#include "formula.cuh"

// Watcher list entry. blocker_lit is a non-falsified lit in the clause used as
// a fast-path: if it's already true, we know the clause is satisfied without
// touching the clause's literals at all.
//
// clause_idx is kept as `int` for compact storage (8-byte struct); it implicitly
// promotes to size_t at indexing sites.
struct Watcher {
    int clause_idx;
    int blocker_lit;
};

// Per-thread arena pointers (raw, into thrust::device_vector storage owned by main()).
//
// Strides per thread:
//   assignment, branched:                                             n_vars
//   decision_var, var_order, trail, trail_lim:                        n_vars
//   watch_size:                                                       2 * n_vars
//   watched_pos:                                                      2 * n_clauses
//   watch_data:                                                       total_lit_occurrences
//
// watch_offset is shared (read-only) across all threads — sized 2 * n_vars + 1.
// trail_size and prop_head live in kernel-local size_t scalars; no global slot needed.
struct ArenaCtx {
    int8_t *assignment; // {-1, 0, 1}
    int *decision_var; // var index per decision level (0-based)
    uint8_t *branched; // 0/1 flag per decision level
    const std::size_t *var_order; // permutation of var indices

    // Two-watched-literals state (per thread):
    Watcher *watch_data; // total_lit_occurrences entries per thread
    std::size_t *watch_size; // 2 * n_vars entries per thread
    std::size_t *watched_pos; // 2 * n_clauses entries per thread (slot 0/1 per clause)
    int *trail; // n_vars entries per thread (DIMACS-signed lits)
    std::size_t *trail_lim; // n_vars entries per thread (trail position per dl)

    // Shared, read-only across all threads:
    const std::size_t *watch_offset; // 2 * n_vars + 1 entries (prefix-sum of bucket capacities)
};

// Per-thread slice of an ArenaCtx. Each span is already offset to this thread's
// region; watch_offset is the one shared, read-only span.
struct ThreadView {
    cuda::std::span<int8_t> assign;
    cuda::std::span<int> decision_var;
    cuda::std::span<uint8_t> branched;
    cuda::std::span<const std::size_t> var_order;
    cuda::std::span<int> trail;
    cuda::std::span<std::size_t> trail_lim;
    cuda::std::span<Watcher> watch_data;
    cuda::std::span<std::size_t> watch_size;
    cuda::std::span<std::size_t> watched_pos;
    cuda::std::span<const std::size_t> watch_offset;

    __device__ ThreadView(FlatFormulaView f, ArenaCtx const& a, int tid)
    {
        auto t = static_cast<std::ptrdiff_t>(tid);
        auto v_off = t * static_cast<std::ptrdiff_t>(f.n_vars);
        auto b_off = t * 2 * static_cast<std::ptrdiff_t>(f.n_vars);
        auto p_off = t * 2 * static_cast<std::ptrdiff_t>(f.n_clauses);
        auto total_lit_occ = static_cast<std::ptrdiff_t>(a.watch_offset[2 * f.n_vars]);
        auto w_off = t * total_lit_occ;

        assign = cuda::std::span<int8_t>{a.assignment + v_off, f.n_vars};
        decision_var = cuda::std::span<int>{a.decision_var + v_off, f.n_vars};
        branched = cuda::std::span<uint8_t>{a.branched + v_off, f.n_vars};
        
        var_order = cuda::std::span<const std::size_t>{a.var_order + v_off, f.n_vars};
        
        trail = cuda::std::span<int>{a.trail + v_off, f.n_vars};
        trail_lim = cuda::std::span<std::size_t>{a.trail_lim + v_off, f.n_vars};
        
        watch_data = cuda::std::span<Watcher>{a.watch_data + w_off, static_cast<std::size_t>(total_lit_occ)};
        watch_size = cuda::std::span<std::size_t>{a.watch_size + b_off, 2 * f.n_vars};
        watched_pos = cuda::std::span<std::size_t>{a.watched_pos + p_off, 2 * f.n_clauses};
        watch_offset = cuda::std::span<const std::size_t>{a.watch_offset, 2 * f.n_vars + 1};
    }
};

constexpr int8_t UNASSIGNED   = -1;
constexpr int8_t ASSIGN_FALSE = 0;
constexpr int8_t ASSIGN_TRUE  = 1;

enum class BcpResult : int { OK, CONFLICT };
enum class LitVal : int { F = 0, T = 1, U = 2 };

__device__ inline std::size_t var_of(int lit) { return (lit > 0 ? lit : -lit) - 1; }
__device__ inline std::size_t lit_idx(int lit) { return 2 * var_of(lit) + (lit > 0 ? 0u : 1u); }
__device__ inline int8_t polarity_of(int lit) { return lit > 0 ? ASSIGN_TRUE : ASSIGN_FALSE; }

// Verdict codes written into result_status[0].
constexpr int VERDICT_SAT   = 0;
constexpr int VERDICT_UNSAT = 1;
constexpr int VERDICT_UNDEF = 2;

__global__ 
void portfolio_dpll(
   FlatFormulaView formula,
   int n_threads,
   ArenaCtx arena,
   int *terminate_flag,
   int *winner_thread,
   int *result_status
);
