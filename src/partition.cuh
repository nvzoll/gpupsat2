#pragma once

#include <cstddef>
#include <vector>

#include <cuda/std/cstdint>

#include "cnf.h"
#include "lit.cuh"

// Pick the k variables with the most literal occurrences in the formula.
// Ties are broken by lower variable index, so the result is deterministic.
// Returned Var values are 0-based and use the same encoding as the rest of
// the pipeline (see lit.cuh). Caller must ensure k <= cnf.n_vars.
std::vector<Var> pickTopKByOccurrence(ParsedCnf const& cnf, std::size_t k);
