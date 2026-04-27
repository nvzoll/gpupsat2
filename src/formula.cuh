#pragma once

#include <thrust/device_vector.h>

#include "cnf.h"

// Flat structure-of-arrays clause storage. Owned by the host via the two thrust vectors;
// the kernel sees raw pointers via FlatFormulaView. Literals are signed DIMACS ints;
// clause offsets are size_t positions into the literal buffer.
struct FlatFormulaView {
    std::size_t n_vars;
    std::size_t n_clauses;
    // flat: all clause literals concatenated
    const int *literals; 
    // size n_clauses + 1; clause c spans [offsets[c], offsets[c+1])
    const std::size_t *clause_offsets; 
};

struct FlatFormula {
    std::size_t n_vars = 0;
    std::size_t n_clauses = 0;

    thrust::device_vector<int> literals;
    thrust::device_vector<std::size_t> clause_offsets;

    explicit FlatFormula(ParsedCnf const& cnf) 
        : n_vars{cnf.n_vars}
        , n_clauses{cnf.n_clauses}
        , literals{cnf.literals_flat}
        , clause_offsets{cnf.clause_offsets} {

        };

    FlatFormulaView view() const {
        return FlatFormulaView {
            .n_vars = n_vars,
            .n_clauses = n_clauses,
            .literals = thrust::raw_pointer_cast(literals.data()),
            .clause_offsets = thrust::raw_pointer_cast(clause_offsets.data()),
        };
    }
};
