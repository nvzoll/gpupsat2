#include "dpll.cuh"

#include <cuda/atomic>

#include "stats.cuh"

DEVICE bool DpllSolver::shouldStop(int* terminate_flag)
{
    auto term_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{ *terminate_flag };
    return term_ref.load(cuda::memory_order_acquire) != 0;
}

DEVICE auto DpllSolver::pickUnassigned() const -> cu::optional<Var>
{
    cu::optional<Var> best;
    float best_act = -1.0f;

    for (Var v = 0; v < m_formula.n_vars; ++v) {
        if (m_threadView.assignment[v] != LitVal::U) {
            continue;
        }

        float a = m_threadView.activity[v];
        if (a > best_act) {
            best_act = a;
            best = v;
        }
    }

    return best;
}

DEVICE void DpllSolver::decide(Var var)
{
    LitVal saved = m_threadView.phase[var];
    Lit dec{ var, saved == LitVal::F };

    m_threadView.trail_lim[m_decisionLevel] = m_trailSize;
    m_threadView.decision_lit[m_decisionLevel] = dec;

    m_decisionLevel += 1;

    m_twl.pushAssign(dec, REASON_DECISION);
    m_threadView.stats.decisions[0] += 1;
}

DEVICE void DpllSolver::rewindTrailTo(std::size_t target)
{
    while (m_trailSize > target) {
        m_trailSize -= 1;
        Lit L = m_threadView.trail[m_trailSize];
        m_threadView.phase[L.var()] = L.polarity();
        m_threadView.assignment[L.var()] = LitVal::U;
    }
}

DEVICE void DpllSolver::backjumpTo(int level)
{
    rewindTrailTo(m_threadView.trail_lim[level]);
    m_decisionLevel = static_cast<std::size_t>(level);
    m_propHead = m_trailSize;
}

DEVICE void DpllSolver::restart()
{
    rewindTrailTo(m_threadView.trail_lim[0]);
    m_decisionLevel = 0;
    m_propHead = m_trailSize;
    m_threadView.stats.restarts[0] += 1;
}

DEVICE void DpllSolver::restartAndFlush()
{
    restart();
    m_twl.flushLearned();
}

DEVICE bool DpllSolver::shouldRestart()
{
    if (m_conflictsSinceRestart < m_restartConflictBudget) {
        return false;
    }
    m_conflictsSinceRestart = 0;
    m_restartConflictBudget = static_cast<std::size_t>(
        static_cast<float>(m_restartConflictBudget) * m_threadView.cfg.restart.growthFactor
    );
    return true;
}

DEVICE void DpllSolver::mergeReasonLit(
    Lit q,
    Var resolved_var,
    int& unresolved_at_level,
    std::size_t& out_size,
    std::size_t& n_to_clear
)
{
    Var v = q.var();

    if (v == resolved_var) {
        return;
    }

    auto& seen = m_threadView.cdcl.seen;
    auto& level = m_threadView.cdcl.level;

    if (seen[v]) {
        return;
    }

    if (level[v] == 0) {
        return;
    }

    seen[v] = 1;
    m_threadView.cdcl.to_clear[n_to_clear] = v;
    n_to_clear += 1;
    m_twl.bumpVar(v);

    if (static_cast<std::size_t>(level[v]) == m_decisionLevel) {
        unresolved_at_level += 1;
    }
    else {
        m_threadView.cdcl.learn_buf[out_size] = q;
        out_size += 1;
    }
}

DEVICE Var DpllSolver::nextSeenAtCurrentLevel(std::size_t& trail_idx) const
{
    auto& seen = m_threadView.cdcl.seen;
    auto& level = m_threadView.cdcl.level;
    auto& trail = m_threadView.trail;

    while (true) {
        trail_idx -= 1;
        Var v = trail[trail_idx].var();
        if (seen[v] && static_cast<std::size_t>(level[v]) == m_decisionLevel) {
            return v;
        }
    }
}

DEVICE int DpllSolver::promoteHighestLevelToSlotOne(cu::span<Lit> learn_buf, std::size_t out_size) const
{
    auto& level = m_threadView.cdcl.level;

    int bj_level = 0;
    std::size_t max_pos = 1;
    for (std::size_t i = 1; i < out_size; ++i) {
        int lv = level[learn_buf[i].var()];
        if (lv > bj_level) {
            bj_level = lv;
            max_pos = i;
        }
    }

    if (out_size >= 2 && max_pos != 1) {
        Lit tmp = learn_buf[1];
        learn_buf[1] = learn_buf[max_pos];
        learn_buf[max_pos] = tmp;
    }

    return bj_level;
}

DEVICE void DpllSolver::clearSeenWatermark(cu::span<const Var> to_clear, std::size_t n)
{
    auto& seen = m_threadView.cdcl.seen;
    for (std::size_t k = 0; k < n; ++k) {
        seen[to_clear[k]] = 0;
    }
}

DEVICE auto DpllSolver::analyze(int conflict_idx) -> AnalyzeResult
{
    StatTimer t{ m_threadView.stats.cycles_analyze.data() };
    auto learn_buf = m_threadView.cdcl.learn_buf;

    std::size_t out_size = 1;
    learn_buf[0] = Lit{ 0 };

    int unresolved_at_level = 0;
    std::size_t trail_idx = m_trailSize;
    int c = conflict_idx;
    Var resolved_var = static_cast<Var>(-1);
    std::size_t n_to_clear = 0;
    std::size_t uip_trail_idx = 0;

    while (true) {
        m_twl.bumpClauseActivity(static_cast<std::size_t>(c));

        for (Lit q : m_twl.clauseLits(static_cast<std::size_t>(c))) {
            mergeReasonLit(q, resolved_var, unresolved_at_level, out_size, n_to_clear);
        }

        Var v = nextSeenAtCurrentLevel(trail_idx);

        unresolved_at_level -= 1;
        if (unresolved_at_level == 0) {
            uip_trail_idx = trail_idx;
            break;
        }

        c = m_threadView.cdcl.reason[v];
        resolved_var = v;
    }

    learn_buf[0] = ~m_threadView.trail[uip_trail_idx];

    int bj_level = promoteHighestLevelToSlotOne(learn_buf, out_size);

    clearSeenWatermark(m_threadView.cdcl.to_clear, n_to_clear);

    m_twl.decayVarActivity();

    return AnalyzeResult{
        .learned = cu::span<const Lit>{ learn_buf.data(), out_size },
        .bj_level = bj_level,
    };
}

DEVICE bool DpllSolver::consumeFlushSignalAndRestart()
{
    if (!m_twl.needsFlush()) {
        return false;
    }
    m_twl.clearFlushSignal();
    restartAndFlush();
    return true;
}

DEVICE bool DpllSolver::tryLearnAndBackjump(cu::span<const Lit> learned, int bj_level)
{
    if (m_twl.wouldOverflow(learned)) {
        m_threadView.stats.learn_overflow_rejections[0] += 1;
        restart();
        m_twl.evictNonGlue();
        if (m_twl.wouldOverflow(learned)) {
            m_twl.flushLearned();
        }
        return false;
    }
    backjumpTo(bj_level);
    m_twl.addLearnedClause(learned);
    return true;
}

DEVICE bool DpllSolver::assertCubeAtLevelZero(cu::span<const Lit> assumptions)
{
    for (Lit lit : assumptions) {
        LitVal cur = m_threadView.assignment[lit.var()];
        if (cur == LitVal::U) {
            m_twl.pushAssign(lit, REASON_ASSUMPTION);
            continue;
        }
        if (cur != lit.polarity()) {
            return false;
        }
    }
    return true;
}

DEVICE int DpllSolver::mainLoop(int* terminate_flag)
{
    while (true) {
        if (shouldStop(terminate_flag)) {
            return VERDICT_UNDEF;
        }

        if (shouldRestart()) {
            restart();
        }

        auto next_v = pickUnassigned();
        if (!next_v) {
            return VERDICT_SAT;
        }

        decide(next_v.value());

        while (true) {
            auto conflict_idx = m_twl.propagate();
            if (consumeFlushSignalAndRestart()) {
                break;
            }

            if (!conflict_idx) {
                break;
            }

            if (m_decisionLevel == 0) {
                return VERDICT_UNSAT;
            }

            auto [learned, bj] = analyze(conflict_idx.value());
            m_conflictsSinceRestart += 1;
            m_threadView.stats.conflicts[0] += 1;

            std::uint64_t cap = m_threadView.cfg.cdcl.maxConflicts;
            if (cap != 0 && m_threadView.stats.conflicts[0] >= cap) {
                return VERDICT_UNDEF;
            }

            if (!tryLearnAndBackjump(learned, bj)) {
                break;
            }
        }
    }
}

DEVICE int DpllSolver::solve(int* terminate_flag)
{
    if (m_twl.init() == BcpResult::CONFLICT) {
        return VERDICT_UNSAT;
    }

    if (m_twl.propagate()) {
        return VERDICT_UNSAT;
    }

    return mainLoop(terminate_flag);
}

DEVICE int DpllSolver::solveWithAssumptions(cu::span<const Lit> assumptions, int* terminate_flag)
{
    if (m_twl.init() == BcpResult::CONFLICT) {
        return VERDICT_UNSAT;
    }

    if (m_twl.propagate()) {
        return VERDICT_UNSAT;
    }

    if (!assertCubeAtLevelZero(assumptions)) {
        return VERDICT_UNSAT;
    }

    if (m_twl.propagate()) {
        return VERDICT_UNSAT;
    }

    return mainLoop(terminate_flag);
}
