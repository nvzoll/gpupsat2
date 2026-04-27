#include "dpll.cuh"

#include <cuda/atomic>

namespace {

__device__ bool should_stop(int *terminate_flag)
{
    auto term_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{*terminate_flag};
    return term_ref.load(cuda::memory_order_acquire) != 0;
}

} // namespace

__device__ auto DpllSolver::pickUnassigned() const -> cuda::std::optional<std::size_t>
{
    for (std::size_t candidate : m_threadView.var_order) {
        if (m_threadView.assign[candidate] == UNASSIGNED) {
            return cuda::std::optional<std::size_t>{candidate};
        }
    }
    return cuda::std::nullopt;
}

__device__ void DpllSolver::decide(int var)
{
    m_threadView.trail_lim[m_dl] = m_trailSize;
    m_threadView.decision_var[m_dl] = var;
    m_threadView.branched[m_dl]  = 0;
    m_twl.pushAssign(var + 1); // first try TRUE polarity (DIMACS-signed)
    m_dl += 1;
}

__device__ void DpllSolver::rewindTrailTo(std::size_t target)
{
    while (m_trailSize > target) {
        m_trailSize -= 1;
        int L = m_threadView.trail[m_trailSize];
        m_threadView.assign[var_of(L)] = UNASSIGNED;
    }
}

__device__ bool DpllSolver::flipOrUnwind()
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
    std::size_t target = m_threadView.trail_lim[m_dl - 1];
    rewindTrailTo(target);

    int var = m_threadView.decision_var[m_dl - 1];
    // First branch always assigned TRUE (see decide); flip is FALSE.
    m_threadView.assign[var] = ASSIGN_FALSE;
    m_threadView.trail[m_trailSize] = -(var + 1);
    m_trailSize += 1;
    m_threadView.branched[m_dl - 1] = 1;
    m_propHead = target;
    
    return true;
}

__device__ int DpllSolver::solve(int *terminate_flag)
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

        decide(static_cast<int>(next_v.value()));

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
