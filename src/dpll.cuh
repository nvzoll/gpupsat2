#pragma once

#include <cuda/std/optional>

#include <thrust/random.h>

#include "twl.cuh"

// DPLL search loop driving the TWL propagator. Naive chronological backtracking,
// VSIDS-driven variable ordering with phase saving.
class DpllSolver {
public:
    DEVICE DpllSolver(FlatFormulaView f, ThreadView const& v, int tid)
        : m_formula{ f }
        , m_threadView{ v }
        , m_tid{ tid }
        , m_twl{ f, v, m_trailSize, m_propHead, m_varInc }
    {
        for (auto& s : m_threadView.assign) {
            s = LitVal::U;
        }
        
        auto rng = thrust::default_random_engine(static_cast<uint32_t>(m_tid) ^ 0x9E3779B9u);
        auto dist = thrust::uniform_real_distribution<float>(0.0f, 1e-6f);
        for (auto& a : m_threadView.activity) {
            a = dist(rng);
        }
    }

    // Returns one of VERDICT_SAT / VERDICT_UNSAT / VERDICT_UNDEF (early stop).
    DEVICE int solve(int* terminate_flag);

private:
    FlatFormulaView m_formula;
    ThreadView m_threadView;
    int m_tid;
    std::size_t m_trailSize = 0;
    std::size_t m_propHead = 0;
    std::size_t m_dl = 0;
    float m_varInc = 1.0f;
    TwlPropagator m_twl;

    // Pick the highest-activity unassigned variable. Returns nullopt only when
    // every variable is assigned (⇒ formula is satisfied).
    DEVICE auto pickUnassigned() const -> cuda::std::optional<Var>;

    DEVICE void decide(Var var);

    // Pop the trail back to `target`, unassigning every popped var.
    DEVICE void rewindTrailTo(std::size_t target);

    // Unwind already-flipped levels; flip the deepest still-open decision.
    // Returns false if backtrack reaches level 0 (UNSAT proven).
    DEVICE bool flipOrUnwind();

    DEVICE static bool shouldStop(int *terminate_flag);
};
