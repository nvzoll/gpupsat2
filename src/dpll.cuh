#pragma once

#include <cuda/std/optional>

#include "twl.cuh"

// DPLL search loop driving the TWL propagator. Naive chronological backtracking,
// per-thread variable ordering pulled from the var_order arena.
class DpllSolver {
public:
    __device__ DpllSolver(FlatFormulaView f, ThreadView const& v, int tid)
        : m_formula{f}
        , m_threadView{v}
        , m_tid{tid}
        , m_twl{f, v, m_trailSize, m_propHead}
    {
        for (auto& v : m_threadView.assign) {
            v = UNASSIGNED;
        }
    }

    // Returns one of VERDICT_SAT / VERDICT_UNSAT / VERDICT_UNDEF (early stop).
    __device__ int solve(int *terminate_flag);

private:
    FlatFormulaView m_formula;
    ThreadView m_threadView;
    int m_tid;
    std::size_t m_trailSize = 0;
    std::size_t m_propHead  = 0;
    std::size_t m_dl = 0;
    TwlPropagator m_twl;

    // Find the next unassigned variable per this thread's order. Returns true and
    // writes the var index to out_var if one exists; returns false if all are assigned.
    __device__ cuda::std::optional<std::size_t> pickUnassigned() const;

    __device__ void decide(int var);

    // Pop the trail back to `target`, unassigning every popped var.
    __device__ void rewindTrailTo(std::size_t target);

    // Unwind already-flipped levels; flip the deepest still-open decision.
    // Returns false if backtrack reaches level 0 (UNSAT proven).
    __device__ bool flipOrUnwind();
};
