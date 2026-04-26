#pragma once

#include <thrust/device_vector.h>

#include "cnf.h"

// Flat structure-of-arrays clause storage. Owned by the host via the two thrust vectors;
// the kernel sees raw int pointers via FlatFormulaView.
struct FlatFormulaView {
    std::size_t n_vars;
    std::size_t n_clauses;
    const int *literals;        // flat: all clause literals concatenated
    const int *clause_offsets;  // size n_clauses + 1; clause c spans [offsets[c], offsets[c+1])
};

struct FlatFormula {
    std::size_t n_vars = 0;
    std::size_t n_clauses = 0;
    
    thrust::device_vector<int> literals;
    thrust::device_vector<int> clause_offsets;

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
