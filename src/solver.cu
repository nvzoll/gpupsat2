#include "solver.cuh"
#include "dpll.cuh"

#include <cuda/atomic>

namespace {

    DEVICE
        void try_win(
            int* terminate_flag,
            int* winner_thread,
            int* result_status,
            int verdict,
            int tid
        ) {
        auto winner_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{ *winner_thread };
        int expected = -1;

        bool exchanged = winner_ref.compare_exchange_strong(expected, tid, cuda::memory_order_acq_rel, cuda::memory_order_relaxed);
        if (exchanged) {
            *result_status = verdict;
            auto term_ref = cuda::atomic_ref<int, cuda::thread_scope_device>{ *terminate_flag };
            term_ref.store(1, cuda::memory_order_release);
        }
    }

} // namespace

GLOBAL
void portfolio_dpll(
    FlatFormulaView f,
    int n_threads,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) {
        return;
    }

    DpllSolver solver{ f, ThreadView{f, arena, tid}, tid };
    if (int verdict = solver.solve(terminate_flag); verdict != VERDICT_UNDEF) {
        try_win(terminate_flag, winner_thread, result_status, verdict, tid);
    }
}
