#include "solver.cuh"

#include <cuda/atomic>

namespace {

constexpr int8_t UNASSIGNED = -1;
constexpr int8_t ASSIGN_FALSE = 0;
constexpr int8_t ASSIGN_TRUE  = 1;

enum class BcpResult : int { OK, CONFLICT };

__device__ BcpResult propagate(FlatFormulaView f, int8_t *assign)
{
    bool changed = true;
    
    while (changed) {
        changed = false;
        
        for (auto c = 0; c < f.n_clauses; ++c) {
            int unset = 0;
            int last_unset_lit = 0;
            bool sat = false;

            std::size_t begin = f.clause_offsets[c];
            std::size_t end = f.clause_offsets[c + 1];
            
            for (auto k = begin; k < end; ++k) {
                int lit = f.literals[k];
                int v = (lit > 0 ? lit : -lit) - 1;
                
                int8_t want = (lit > 0) ? ASSIGN_TRUE : ASSIGN_FALSE;
                int8_t cur = assign[v];

                if (cur == want) { 
                    sat = true; 
                    break; 
                }
                
                if (cur == UNASSIGNED) { 
                    unset += 1; 
                    last_unset_lit = lit; 
                }
            }
            
            if (sat) {
                continue;
            }
            
            if (unset == 0) {
                return BcpResult::CONFLICT;
            }
            
            if (unset == 1) {
                int v = (last_unset_lit > 0 ? last_unset_lit : -last_unset_lit) - 1;
                assign[v] = (last_unset_lit > 0) ? ASSIGN_TRUE : ASSIGN_FALSE;
                changed = true;
            }
        }
    }
    
    return BcpResult::OK;
}

__device__ void try_win(int *terminate_flag, int *winner_thread, int *result_status,
                        int verdict, int tid)
{
    auto winner_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{*winner_thread};
    int expected = -1;
    if (winner_ref.compare_exchange_strong(expected, tid,
                                           cuda::memory_order_acq_rel,
                                           cuda::memory_order_relaxed)) {
        *result_status = verdict;
        auto term_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{*terminate_flag};
        term_ref.store(1, cuda::memory_order_release);
    }
}

__device__ bool should_stop(int *terminate_flag)
{
    auto term_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{*terminate_flag};
    return term_ref.load(cuda::memory_order_acquire) != 0;
}

} // namespace

__global__ void portfolio_dpll(FlatFormulaView f,
                               int n_threads,
                               ArenaCtx arena,
                               int *terminate_flag,
                               int *winner_thread,
                               int *result_status)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) {
        return;
    }

    auto thread_offset = static_cast<std::ptrdiff_t>(tid) * f.n_vars;

    int8_t *assign = arena.assignment + thread_offset;
    int *dec_var = arena.decision_var + thread_offset;
    uint8_t *branched = arena.branched + thread_offset;
    const std::size_t *var_order = arena.var_order + thread_offset;

    for (auto v = 0; v < f.n_vars; ++v) {
        assign[v] = UNASSIGNED;
    }

    int dl = 0;

    while (true) {
        if (should_stop(terminate_flag)) {
            return;
        }

        if (propagate(f, assign) == BcpResult::CONFLICT) {
            // Backtrack to the deepest non-branched decision; flip it.
            while (dl > 0 && branched[dl - 1]) {
                int v = dec_var[dl - 1];
                assign[v] = UNASSIGNED;
                branched[dl - 1] = 0;
                dl -= 1;
            }
            
			if (dl == 0) {
                try_win(terminate_flag, winner_thread, result_status, VERDICT_UNSAT, tid);
                return;
            }
            
			int v = dec_var[dl - 1];
            assign[v] = (assign[v] == ASSIGN_TRUE) ? ASSIGN_FALSE : ASSIGN_TRUE;
            branched[dl - 1] = 1;
            
			continue;
        }

        // Pick next free var per this thread's ordering.
        int next_v = -1;
        for (auto i = 0; i < f.n_vars; ++i) {
            auto candidate = var_order[i];
            
            if (assign[candidate] == UNASSIGNED) { 
                next_v = candidate; 
                break; 
            }
        }
        
		if (next_v == -1) {
            // All assigned, no conflict: SAT.
            try_win(terminate_flag, winner_thread, result_status, VERDICT_SAT, tid);
            return;
        }

        dec_var[dl] = next_v;
        branched[dl] = 0;
        assign[next_v] = ASSIGN_TRUE;
        
		dl += 1;
    }
}
