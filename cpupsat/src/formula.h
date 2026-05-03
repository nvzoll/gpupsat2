#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "cnf.h"
#include "lit.h"

using ClauseView = std::span<const Lit>;

// Flat structure-of-arrays clause storage. Owned by the host via the two
// std::vector members; the per-thread search functions see raw pointers via
// FlatFormulaView. Literals are Lit (Minisat-encoded); clause offsets are
// size_t positions into the literal buffer.
struct FlatFormulaView {
    std::size_t n_vars;
    std::size_t n_clauses;
    // flat: all clause literals concatenated
    const Lit *literals;
    // size n_clauses + 1; clause c spans [offsets[c], offsets[c+1])
    const std::size_t *clause_offsets;

    ClauseView clauseLits(std::size_t c) const {
        std::size_t begin = clause_offsets[c];
        std::size_t end = clause_offsets[c + 1];
        return ClauseView{literals + begin, end - begin};
    }
};

struct FlatFormula {
    std::size_t n_vars = 0;
    std::size_t n_clauses = 0;

    std::vector<Lit> literals;
    std::vector<std::size_t> clause_offsets;

    explicit FlatFormula(ParsedCnf const& cnf)
        : n_vars{cnf.n_vars}
        , n_clauses{cnf.n_clauses}
        , clause_offsets{cnf.clause_offsets}
    {
        literals.reserve(cnf.literals_flat.size());
        for (auto d : cnf.literals_flat) {
            literals.push_back(Lit::fromDimacs(d));
        }
    }

    FlatFormulaView view() const {
        return FlatFormulaView {
            .n_vars = n_vars,
            .n_clauses = n_clauses,
            .literals = literals.data(),
            .clause_offsets = clause_offsets.data(),
        };
    }
};
