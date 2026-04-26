#pragma once

#include <cstdint>

#include "formula.cuh"

// Per-thread arena pointers (raw, into thrust::device_vector storage owned by main()).
struct ArenaCtx {
    int8_t *assignment;
    int *decision_var; 
    uint8_t *branched;
    std::size_t *var_order;
};

// Verdict codes written into result_status[0].
constexpr int VERDICT_SAT   = 0;
constexpr int VERDICT_UNSAT = 1;
constexpr int VERDICT_UNDEF = 2;

__global__ void portfolio_dpll(FlatFormulaView formula,
                               int n_threads,
                               ArenaCtx arena,
                               int *terminate_flag,
                               int *winner_thread,
                               int *result_status);
