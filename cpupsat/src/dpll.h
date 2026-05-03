#pragma once

#include <optional>
#include <random>
#include <span>

#include "twl.h"

// CDCL search loop driving the TWL propagator. Conflict-driven 1-UIP analysis,
// non-chronological backjumping, learned-clause storage, VSIDS variable ordering
// with phase saving. Geometric soft restarts; per-thread learned-cap overflow
// triggers restart-and-flush.
class DpllSolver {
public:
    DpllSolver(FlatFormulaView f, ThreadView const& v, int tid)
        : m_formula{ f }
        , m_threadView{ v }
        , m_tid{ tid }
        , m_twl{ f, v, m_trailSize, m_propHead, m_decisionLevel, m_learnedCount, m_varInc, m_needsFlush }
    {
        for (auto& s : m_threadView.assignment) {
            s = LitVal::U;
        }

        // Reset phase between runs — partition mode reuses arena slices across
        // cubes, so phase saving from a prior cube must not leak into this one.
        for (auto& p : m_threadView.phase) {
            p = LitVal::T;
        }

        for (auto& s : m_threadView.cdcl.seen) {
            s = 0;
        }

        std::mt19937 rng{ static_cast<std::uint32_t>(m_tid) ^ 0x9E3779B9u };
        std::uniform_real_distribution<float> dist{
            m_threadView.cfg.rng.activityInitMin,
            m_threadView.cfg.rng.activityInitMax,
        };
        for (auto& a : m_threadView.activity) {
            a = dist(rng);
        }
    }

    int solve(int* terminate_flag);

    // Like solve(), but asserts a list of literals as level-0 assumptions
    // before any decision is made. A cube literal that's already implied
    // is skipped; one that contradicts a level-0 implication returns
    // VERDICT_UNSAT (the cube is infeasible). Returns SAT/UNSAT/UNDEF
    // with the same meaning as solve(); UNSAT here is local to the cube.
    int solveWithAssumptions(std::span<const Lit> assumptions, int* terminate_flag);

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
        std::span<const Lit> learned;
        int bj_level;
    };

    auto pickUnassigned() const -> std::optional<Var>;
    void decide(Var var);
    void rewindTrailTo(std::size_t target);
    AnalyzeResult analyze(int conflict_idx);
    void backjumpTo(int level);
    void restart();
    void restartAndFlush();
    bool shouldRestart();

    void mergeReasonLit(
        Lit q,
        Var resolved_var,
        int& unresolved_at_level,
        std::size_t& out_size,
        std::size_t& n_to_clear
    );

    Var nextSeenAtCurrentLevel(std::size_t& trail_idx) const;
    int promoteHighestLevelToSlotOne(std::span<Lit> learn_buf, std::size_t out_size) const;
    void clearSeenWatermark(std::span<const Var> to_clear, std::size_t n);

    bool consumeFlushSignalAndRestart();
    bool tryLearnAndBackjump(std::span<const Lit> learned, int bj_level);

    int mainLoop(int* terminate_flag);
    bool assertCubeAtLevelZero(std::span<const Lit> assumptions);

    static bool shouldStop(int* terminate_flag);
};
