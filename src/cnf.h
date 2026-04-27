#pragma once

#include <cstddef>
#include <span>
#include <vector>
#include <string_view>

// Parsed DIMACS CNF in flat int form. Literal encoding follows DIMACS:
//   +v means variable v (1-based) is asserted positive
//   -v means variable v is asserted negative
// Clause c spans [clause_offsets[c], clause_offsets[c+1]) in literals_flat.
struct ParsedCnf {
    enum class PreprocessResult { OK, UNSAT };

    std::size_t n_vars = 0;
    std::size_t n_clauses = 0;
    std::vector<int> literals_flat;
    std::vector<std::size_t> clause_offsets;

    explicit ParsedCnf(std::string_view path);

    PreprocessResult preprocess();

    std::span<const int> clauseLits(std::size_t c) const {
        std::size_t begin = clause_offsets[c];
        std::size_t end = clause_offsets[c + 1];
        return std::span<const int>{literals_flat.data() + begin, end - begin};
    }
};
