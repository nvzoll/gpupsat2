#pragma once

#include <cuda/std/optional>
#include <cuda/std/span>

#include <thrust/random.h>

#include "twl.cuh" 

// CDCL search loop driving the TWL propagator. Conflict-driven 1-UIP analysis,
// non-chronological backjumping, learned-clause storage, VSIDS variable ordering
// with phase saving. Per-thread learned-cap overflow triggers restart-and-flush.
class DpllSolver {
public:
    DEVICE DpllSolver(FlatFormulaView f, ThreadView const& v, int tid)
        : m_formula{ f }
        , m_threadView{ v }
        , m_tid{ tid }
        , m_twl{ f, v, m_trailSize, m_propHead, m_decisionLevel, m_learnedCount, m_varInc, m_needsFlush }
    {
        for (auto& s : m_threadView.assign) {
            s = LitVal::U;
        }

        for (auto& s : m_threadView.cdcl.seen) {
            s = 0;
        }

        auto rng = thrust::default_random_engine(static_cast<uint32_t>(m_tid) ^ 0x9E3779B9u);
        auto dist = thrust::uniform_real_distribution<float>(0.0f, 1e-6f);
        for (auto& a : m_threadView.activity) {
            a = dist(rng);
        }
    }

    DEVICE int solve(int* terminate_flag);

private:
    FlatFormulaView m_formula;
    ThreadView m_threadView;

    int m_tid;

    std::size_t m_trailSize = 0;
    std::size_t m_propHead = 0;
    std::size_t m_decisionLevel = 0;
    std::size_t m_learnedCount = 0;

    float m_varInc = 1.0f;
    bool m_needsFlush = false;

    TwlPropagator m_twl;

    struct AnalyzeResult {
        // view into m_threadView.cdcl.learn_buf
        cuda::std::span<const Lit> learned;
        int bj_level;
    };

    // Pick the highest-activity unassigned variable. Returns nullopt only when
    // every variable is assigned (⇒ formula is satisfied).
    DEVICE auto pickUnassigned() const -> cuda::std::optional<Var>;

    DEVICE void decide(Var var);

    // Pop the trail back to `target`, unassigning every popped var.
    DEVICE void rewindTrailTo(std::size_t target);

    // 1-UIP conflict analysis. Resolves through reasons starting from the conflict
    // clause until exactly one lit at the current decision level remains. Bumps
    // every var seen during resolution. Writes the learned clause into
    // m_threadView.cdcl.learn_buf (slot 0 = asserting lit, slot 1 = highest-level
    // falsified lit) and returns a span over the populated prefix plus the
    // backjump level.
    DEVICE AnalyzeResult analyze(int conflict_idx);

    // Rewind trail and decision stack to `level`. Sets m_decisionLevel = level,
    // m_propHead = m_trailSize (the post-rewind size), so the next pushAssign
    // (typically the asserting lit from a learned clause) will be re-propagated.
    DEVICE void backjumpTo(int level);

    // Drop all learned clauses + watchers, rewind to level 0, retain activity.
    // Triggered when the per-thread learned-cap can't admit a new clause.
    DEVICE void restartAndFlush();

    DEVICE static bool shouldStop(int* terminate_flag);
};
