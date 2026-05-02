#pragma once

#include <cuda/std/optional>
#include <cuda/std/span>

#include <thrust/random.h>

#include "twl.cuh"

// CDCL search loop driving the TWL propagator. Conflict-driven 1-UIP analysis,
// non-chronological backjumping, learned-clause storage, VSIDS variable ordering
// with phase saving. Geometric soft restarts; per-thread learned-cap overflow
// triggers restart-and-flush.
class DpllSolver {
public:
    DEVICE DpllSolver(FlatFormulaView f, ThreadView const& v, int tid)
        : m_formula{ f }
        , m_threadView{ v }
        , m_tid{ tid }
        , m_twl{ f, v, m_trailSize, m_propHead, m_decisionLevel, m_learnedCount, m_varInc, m_needsFlush }
    {
        for (auto& s : m_threadView.assignment) {
            s = LitVal::U;
        }

        for (auto& s : m_threadView.cdcl.seen) {
            s = 0;
        }

        auto rng = thrust::default_random_engine(static_cast<uint32_t>(m_tid) ^ 0x9E3779B9u);
        auto dist = thrust::uniform_real_distribution<float>(
            m_threadView.cfg.rng.activityInitMin,
            m_threadView.cfg.rng.activityInitMax
        );
        for (auto& a : m_threadView.activity) {
            a = dist(rng);
        }
    }

    DEVICE int solve(int* terminate_flag);

    // Like solve(), but asserts a list of literals as level-0 assumptions
    // before any decision is made. A cube literal that's already implied
    // is skipped; one that contradicts a level-0 implication returns
    // VERDICT_UNSAT (the cube is infeasible). Returns SAT/UNSAT/UNDEF
    // with the same meaning as solve(); UNSAT here is local to the cube.
    DEVICE int solveWithAssumptions(cu::span<const Lit> assumptions, int* terminate_flag);

private:
    FlatFormulaView m_formula;
    ThreadView m_threadView;

    int m_tid;

    std::size_t m_trailSize = 0;
    std::size_t m_propHead = 0;
    std::size_t m_decisionLevel = 0;
    std::size_t m_learnedCount = 0;

    std::size_t m_conflictsSinceRestart = 0;
    std::size_t m_restartConflictBudget = m_threadView.cfg.restart.initialBudget;

    float m_varInc = 1.0f;
    bool m_needsFlush = false;

    TwlPropagator m_twl;

    struct AnalyzeResult {
        cu::span<const Lit> learned;
        int bj_level;
    };

    DEVICE auto pickUnassigned() const -> cu::optional<Var>;
    DEVICE void decide(Var var);
    DEVICE void rewindTrailTo(std::size_t target);
    DEVICE AnalyzeResult analyze(int conflict_idx);
    DEVICE void backjumpTo(int level);
    DEVICE void restart();
    DEVICE void restartAndFlush();
    DEVICE bool shouldRestart();

    DEVICE void mergeReasonLit(
        Lit q,
        Var resolved_var,
        int& unresolved_at_level,
        std::size_t& out_size,
        std::size_t& n_to_clear
    );

    DEVICE Var nextSeenAtCurrentLevel(std::size_t& trail_idx) const;
    DEVICE int promoteHighestLevelToSlotOne(cu::span<Lit> learn_buf, std::size_t out_size) const;
    DEVICE void clearSeenWatermark(cu::span<const Var> to_clear, std::size_t n);

    DEVICE bool consumeFlushSignalAndRestart();
    DEVICE bool tryLearnAndBackjump(cu::span<const Lit> learned, int bj_level);

    DEVICE int mainLoop(int* terminate_flag);
    DEVICE bool assertCubeAtLevelZero(cu::span<const Lit> assumptions);

    DEVICE static bool shouldStop(int* terminate_flag);
};
