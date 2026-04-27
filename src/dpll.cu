#include "dpll.cuh"

#include <cuda/atomic>

DEVICE bool DpllSolver::shouldStop(int* terminate_flag)
{
    auto term_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{ *terminate_flag };
    return term_ref.load(cuda::memory_order_acquire) != 0;
}

DEVICE auto DpllSolver::pickUnassigned() const -> cuda::std::optional<Var>
{
    cuda::std::optional<Var> best;
    float best_act = -1.0f;

    for (Var v = 0; v < m_formula.n_vars; ++v) {
        if (m_threadView.assign[v] != LitVal::U) {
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
    Lit dec{ var, saved == LitVal::F }; // sign=true means negative literal (var=FALSE)
    
    m_threadView.trail_lim[m_decisionLevel] = m_trailSize;
    m_threadView.decision_lit[m_decisionLevel] = dec;
    
    m_decisionLevel += 1;
    
    m_twl.pushAssign(dec, REASON_DECISION);
}

DEVICE void DpllSolver::rewindTrailTo(std::size_t target)
{
    while (m_trailSize > target) {
        m_trailSize -= 1;
        Lit L = m_threadView.trail[m_trailSize];
        m_threadView.phase[L.var()] = L.polarity(); // save before unassign
        m_threadView.assign[L.var()] = LitVal::U;
    }
}

DEVICE void DpllSolver::backjumpTo(int level)
{
    rewindTrailTo(m_threadView.trail_lim[level]);
    m_decisionLevel = static_cast<std::size_t>(level);
    m_propHead = m_trailSize;
}

DEVICE void DpllSolver::restartAndFlush()
{
    rewindTrailTo(m_threadView.trail_lim[0]);
    m_decisionLevel = 0;
    m_propHead = m_trailSize;
    m_twl.flushLearned();
}

DEVICE auto DpllSolver::analyze(int conflict_idx) -> AnalyzeResult
{
    auto& seen = m_threadView.cdcl.seen;
    auto& level = m_threadView.cdcl.level;
    auto& reason = m_threadView.cdcl.reason;
    auto& trail = m_threadView.trail;

    auto learn_buf = m_threadView.cdcl.learn_buf;
    auto to_clear = m_threadView.cdcl.to_clear;

    std::size_t out_size = 1; // slot 0 reserved for asserting lit
    learn_buf[0] = Lit{ 0 };    // placeholder

    int pathC = 0;

    std::size_t trail_idx = m_trailSize;
    int c = conflict_idx;

    Var resolved_var = static_cast<Var>(-1);

    std::size_t n_to_clear = 0;
    std::size_t uip_trail_idx = 0;

    while (true) {
        m_twl.bumpClauseActivity(static_cast<std::size_t>(c));

        cuda::std::span<const Lit> lits = m_twl.clauseLits(static_cast<std::size_t>(c));

        for (Lit q : lits) {
            Var v = q.var();

            if (v == resolved_var) {
                continue;
            }

            if (seen[v]) {
                continue;
            }

            if (level[v] == 0) {
                continue; // resolve away level-0 facts
            }

            seen[v] = 1;
            to_clear[n_to_clear] = v;
            n_to_clear += 1;
            m_twl.bumpVar(v);

            if (static_cast<std::size_t>(level[v]) == m_decisionLevel) {
                pathC += 1;
            }
            else {
                learn_buf[out_size] = q;
                out_size += 1;
            }
        }

        // Walk trail backward to next current-level seen var. Bounded by the
        // current decision level's trail-lim because at least one current-level
        // var (with seen=1) must exist while pathC > 0.
        Var v;
        while (true) {
            trail_idx -= 1;
            v = trail[trail_idx].var();
            if (seen[v] && static_cast<std::size_t>(level[v]) == m_decisionLevel) {
                break;
            }
        }

        pathC -= 1;
        if (pathC == 0) {
            uip_trail_idx = trail_idx;
            break;
        }

        c = reason[v];
        resolved_var = v;
    }

    // Asserting lit = ~ (UIP var's lit on the trail).
    learn_buf[0] = ~m_threadView.trail[uip_trail_idx];

    // Move max-level lit (excluding slot 0) to slot 1 — TWL invariant after backjump.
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

    // Clear seen[] via the watermark stack.
    for (std::size_t k = 0; k < n_to_clear; ++k) {
        seen[to_clear[k]] = 0;
    }

    // VSIDS decay (one step per conflict).
    m_twl.decayVarActivity();

    return AnalyzeResult{
        .learned = cuda::std::span<const Lit>{ learn_buf.data(), out_size },
        .bj_level = bj_level,
    };
}

DEVICE int DpllSolver::solve(int* terminate_flag)
{
    if (m_twl.init() == BcpResult::CONFLICT) {
        return VERDICT_UNSAT;
    }

    if (m_twl.propagate()) {
        return VERDICT_UNSAT;
    }

    while (true) {
        if (shouldStop(terminate_flag)) {
            return VERDICT_UNDEF;
        }

        auto next_v = pickUnassigned();
        if (!next_v) {
            return VERDICT_SAT;
        }

        decide(next_v.value());

        // Propagate to fixpoint, learning + backjumping on conflicts.
        while (true) {
            auto conflict_idx = m_twl.propagate();
            if (m_twl.needsFlush()) {
                m_twl.clearFlushSignal();
                restartAndFlush();
                break;
            }

            if (!conflict_idx) {
                break;
            }

            if (m_decisionLevel == 0) {
                return VERDICT_UNSAT;
            }

            auto [learned, bj] = analyze(conflict_idx.value());

            if (m_twl.wouldOverflow(learned)) {
                restartAndFlush();
                break;
            }

            backjumpTo(bj);
            m_twl.addLearnedClause(learned);
            // addLearnedClause pushed the asserting lit; the next propagate()
            // iteration of this inner loop continues from there.
        }
    }
}
