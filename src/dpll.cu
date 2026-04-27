#include "dpll.cuh"

#include <cuda/atomic>

namespace {

DEVICE bool should_stop(int *terminate_flag)
{
    auto term_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{*terminate_flag};
    return term_ref.load(cuda::memory_order_acquire) != 0;
}

} // namespace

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
    Lit dec{var, saved == LitVal::F}; // sign=true means negative literal (var=FALSE)
    m_threadView.trail_lim[m_dl] = m_trailSize;
    m_threadView.decision_lit[m_dl] = dec;
    m_threadView.branched[m_dl] = 0;
    m_twl.pushAssign(dec);
    m_dl += 1;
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

DEVICE bool DpllSolver::flipOrUnwind()
{
    // Pop already-flipped levels.
    while (m_dl > 0 && m_threadView.branched[m_dl - 1]) {
        rewindTrailTo(m_threadView.trail_lim[m_dl - 1]);
        m_threadView.branched[m_dl - 1] = 0;
        m_dl -= 1;
    }

    if (m_dl == 0) {
        return false; // UNSAT: nothing left to flip.
    }

    // Rewind to just before the surviving decision and re-push it with flipped polarity.
    Lit flipped = ~m_threadView.decision_lit[m_dl - 1];
    std::size_t target = m_threadView.trail_lim[m_dl - 1];
    rewindTrailTo(target);

    m_threadView.assign[flipped.var()] = flipped.polarity();
    m_threadView.trail[m_trailSize] = flipped;
    m_trailSize += 1;
    m_threadView.branched[m_dl - 1] = 1;
    m_propHead = target;

    return true;
}

DEVICE int DpllSolver::solve(int *terminate_flag)
{
    if (m_twl.init() == BcpResult::CONFLICT) {
        return VERDICT_UNSAT;
    }
    
    if (m_twl.propagate() == BcpResult::CONFLICT) {
        return VERDICT_UNSAT;
    }

    while (true) {
        if (should_stop(terminate_flag)) {
            return VERDICT_UNDEF;
        }

        auto next_v = pickUnassigned();
        if (!next_v) {
            return VERDICT_SAT;
        }

        decide(next_v.value());

        // Propagate to fixpoint, backtracking on conflicts.
        while (true) {
            if (m_twl.propagate() == BcpResult::OK) {
                break;
            }
            
            if (!flipOrUnwind()) {
                return VERDICT_UNSAT;
            }
            // Loop back to propagate the flipped lit.
        }
    }
}
