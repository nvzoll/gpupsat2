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
    int verdict = solver.solve(terminate_flag);
    arena.stats.exit_reason[tid] = verdict;
    if (verdict != VERDICT_UNDEF) {
        try_win(terminate_flag, winner_thread, result_status, verdict, tid);
    }
}

// CUBE_VARS_MAX matches the --cube-vars sanity cap enforced on the host
// (see Args parsing in main.cu). With strict 1:1 cube/thread mapping, k=30
// already implies > 1B threads, which is comfortably above any realistic
// kernel grid.
constexpr std::size_t CUBE_VARS_MAX = 30;

GLOBAL
void partition_dpll(
    FlatFormulaView f,
    int n_threads,
    int n_cubes,
    cu::span<const Var> cube_vars,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status,
    int* n_unsat_cubes
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) {
        return;
    }

    Lit cube_buf[CUBE_VARS_MAX];
    auto k = cube_vars.size();
    auto cube_idx = static_cast<std::uint32_t>(tid);
    for (std::size_t i = 0; i < k; ++i) {
        bool sign_neg = ((cube_idx >> i) & 1u) != 0u;
        cube_buf[i] = Lit{ cube_vars[i], sign_neg };
    }
    auto cube = cu::span<const Lit>{ cube_buf, k };

    DpllSolver solver{ f, ThreadView{f, arena, tid}, tid };
    int verdict = solver.solveWithAssumptions(cube, terminate_flag);
    arena.stats.exit_reason[tid] = verdict;

    if (verdict == VERDICT_SAT) {
        try_win(terminate_flag, winner_thread, result_status, VERDICT_SAT, tid);
        return;
    }

    if (verdict == VERDICT_UNSAT) {
        auto ref = cuda::atomic_ref<int, cuda::thread_scope_device>{ *n_unsat_cubes };
        int prev = ref.fetch_add(1, cuda::memory_order_acq_rel);
        if (prev + 1 == n_cubes) {
            try_win(terminate_flag, winner_thread, result_status, VERDICT_UNSAT, tid);
        }
    }
}
