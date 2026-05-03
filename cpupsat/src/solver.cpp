#include "solver.h"
#include "dpll.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace {

    void try_win(
        int* terminate_flag,
        int* winner_thread,
        int* result_status,
        int verdict,
        int tid
    ) {
        auto winner_ref = std::atomic_ref<int>{ *winner_thread };
        int expected = -1;

        bool exchanged = winner_ref.compare_exchange_strong(expected, tid, std::memory_order_acq_rel, std::memory_order_relaxed);
        if (exchanged) {
            *result_status = verdict;
            auto term_ref = std::atomic_ref<int>{ *terminate_flag };
            term_ref.store(1, std::memory_order_release);
        }
    }

} // namespace

// CUBE_VARS_MAX matches the --cube-vars sanity cap enforced on the host
// (see Args parsing in main.cpp). With strict 1:1 cube/thread mapping, k=30
// already implies > 1B cubes, which is comfortably above any realistic
// problem.
constexpr std::size_t CUBE_VARS_MAX = 30;

void portfolio_dpll(
    int tid,
    FlatFormulaView f,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status
) {
    DpllSolver solver{ f, ThreadView{f, arena, tid}, tid };
    int verdict = solver.solve(terminate_flag);
    arena.stats.exit_reason[tid] = verdict;
    if (verdict != VERDICT_UNDEF) {
        try_win(terminate_flag, winner_thread, result_status, verdict, tid);
    }
}

void partition_dpll(
    int worker_id,
    int cube_idx,
    FlatFormulaView f,
    int n_cubes,
    std::span<const Var> cube_vars,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status,
    int* n_unsat_cubes
) {
    Lit cube_buf[CUBE_VARS_MAX];
    auto k = cube_vars.size();
    auto cidx = static_cast<std::uint32_t>(cube_idx);
    for (std::size_t i = 0; i < k; ++i) {
        bool sign_neg = ((cidx >> i) & 1u) != 0u;
        cube_buf[i] = Lit{ cube_vars[i], sign_neg };
    }
    auto cube = std::span<const Lit>{ cube_buf, k };

    // RNG identity = cube_idx so each cube run starts with a distinct activity init,
    // even when reusing the same arena slice across cubes.
    DpllSolver solver{ f, ThreadView{f, arena, worker_id}, cube_idx };
    int verdict = solver.solveWithAssumptions(cube, terminate_flag);
    arena.stats.exit_reason[worker_id] = verdict;

    if (verdict == VERDICT_SAT) {
        try_win(terminate_flag, winner_thread, result_status, VERDICT_SAT, worker_id);
        return;
    }

    if (verdict == VERDICT_UNSAT) {
        auto ref = std::atomic_ref<int>{ *n_unsat_cubes };
        int prev = ref.fetch_add(1, std::memory_order_acq_rel);
        if (prev + 1 == n_cubes) {
            try_win(terminate_flag, winner_thread, result_status, VERDICT_UNSAT, worker_id);
        }
    }
}

namespace {

    // Atomic fetch-add work cursor over [0, n_total). Each worker pulls one item
    // at a time so unbalanced costs don't starve siblings. Workers short-circuit
    // when terminate_flag flips.
    template <typename Fn>
    void run_worker_pool(int n_total, int n_workers, int* terminate_flag, Fn&& body)
    {
        std::atomic<int> next{ 0 };

        auto worker = [&](){
            auto term_ref = std::atomic_ref<int>{ *terminate_flag };
            while (true) {
                int idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_total) {
                    return;
                }
                if (term_ref.load(std::memory_order_acquire) != 0) {
                    return;
                }
                body(idx);
            }
        };

        if (n_workers <= 1) {
            worker();
            return;
        }

        std::vector<std::jthread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int i = 0; i < n_workers; ++i) {
            threads.emplace_back(worker);
        }
        // jthreads join on destruction.
    }

} // namespace

void run_portfolio(
    FlatFormulaView formula,
    int n_threads,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status,
    int n_workers
) {
    run_worker_pool(n_threads, n_workers, terminate_flag, [&](int tid) {
        portfolio_dpll(tid, formula, arena, terminate_flag, winner_thread, result_status);
    });
}

void run_partition(
    FlatFormulaView formula,
    int n_threads,
    int n_cubes,
    std::span<const Var> cube_vars,
    ArenaCtx arena,
    int* terminate_flag,
    int* winner_thread,
    int* result_status,
    int* n_unsat_cubes
) {
    // Each worker owns a fixed arena slice (worker_id) and pulls cube indices
    // off a shared atomic cursor. n_threads is both the arena count and the
    // worker count; it's already capped to min(-t/--workers, n_cubes) by main.
    std::atomic<int> next_cube{ 0 };

    auto worker = [&](int worker_id) {
        auto term_ref = std::atomic_ref<int>{ *terminate_flag };
        while (true) {
            int cube_idx = next_cube.fetch_add(1, std::memory_order_relaxed);
            if (cube_idx >= n_cubes) {
                return;
            }
            if (term_ref.load(std::memory_order_acquire) != 0) {
                return;
            }
            partition_dpll(worker_id, cube_idx, formula, n_cubes, cube_vars,
                arena, terminate_flag, winner_thread, result_status, n_unsat_cubes);
        }
    };

    if (n_threads <= 1) {
        worker(0);
        return;
    }

    std::vector<std::jthread> threads;
    threads.reserve(static_cast<std::size_t>(n_threads));
    for (int i = 0; i < n_threads; ++i) {
        threads.emplace_back(worker, i);
    }
    // jthreads join on destruction.
}
