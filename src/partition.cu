#include "partition.cuh"

#include <algorithm>
#include <cstdlib>

std::vector<Var> pickTopKByOccurrence(ParsedCnf const& cnf, std::size_t k)
{
    auto counts = std::vector<std::size_t>(cnf.n_vars, 0);
    for (int d : cnf.literals_flat) {
        auto v = static_cast<std::size_t>(std::abs(d)) - 1;
        counts[v] += 1;
    }

    auto order = std::vector<Var>(cnf.n_vars);
    for (std::size_t v = 0; v < cnf.n_vars; ++v) {
        order[v] = static_cast<Var>(v);
    }

    auto cmp = [&counts](Var a, Var b) {
        if (counts[a] != counts[b]) {
            return counts[a] > counts[b];
        }
        return a < b;
    };

    std::size_t take = std::min(k, cnf.n_vars);
    std::partial_sort(order.begin(), order.begin() + take, order.end(), cmp);
    order.resize(take);
    return order;
}
