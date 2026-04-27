#include "cnf.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

ParsedCnf::ParsedCnf(std::string_view path): clause_offsets{0}
{
    std::ifstream is(path.data());
    
    auto kill = [path] {
        std::fprintf(stderr, "failed to parse CNF: %s\n", path.data());
        std::exit(3);
    };

    if (!is) {
        kill();
    }

    std::size_t header_n_vars = 0;
    std::size_t header_n_clauses = 0;
    bool header_seen = false;

    std::vector<int> all_tokens{};
    std::string line{};
    
    while (std::getline(is, line)) {
        size_t i = 0;
        
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) {
            i += 1;
        }
        
        if (i == line.size()) {
            continue;
        }
        
        if (line[i] == 'c') {
            continue;
        }
        
        if (line[i] == 'p') {
            std::istringstream iss(line.substr(i));
            std::string tag, fmt;
            iss >> tag >> fmt >> header_n_vars >> header_n_clauses;
            if (tag != "p" || fmt != "cnf") kill();
            header_seen = true;
            continue;
        }
        
        std::istringstream iss(line);
        int lit{};
        
        while (iss >> lit) {
            all_tokens.push_back(lit);
        }
    }

    if (!header_seen) {
        kill();
    }

    n_vars = header_n_vars;

    for (int lit : all_tokens) {
        if (lit == 0) {
            clause_offsets.push_back(literals_flat.size());
        } else {
            if (std::abs(lit) > header_n_vars) {
                kill();
            }
            
            literals_flat.push_back(lit);
        }
    }

    n_clauses = clause_offsets.size() - 1;
}

ParsedCnf::PreprocessResult ParsedCnf::preprocess()
{
    auto clauses = std::vector<std::vector<int>>{};
    clauses.reserve(n_clauses);

    for (std::size_t c = 0; c < n_clauses; ++c) {
        std::size_t begin = clause_offsets[c];
        std::size_t end = clause_offsets[c + 1];
        clauses.emplace_back(literals_flat.begin() + begin, literals_flat.begin() + end);
    }

    // Pass A: dedupe within each clause; drop tautologies; reject empty clauses.
    auto a_out = std::vector<std::vector<int>>{};
    a_out.reserve(clauses.size());
    for (auto& cl : clauses) {
        std::sort(cl.begin(), cl.end());
        cl.erase(std::unique(cl.begin(), cl.end()), cl.end());

        bool tautology = false;
        for (std::size_t i = 1; i < cl.size(); ++i) {
            if (cl[i - 1] == -cl[i]) {
                tautology = true;
                break;
            }
        }

        if (tautology) {
            continue;
        }
        if (cl.empty()) {
            return PreprocessResult::UNSAT;
        }
        a_out.push_back(std::move(cl));
    }
    clauses = std::move(a_out);

    // Pass B: unit propagation to fixpoint.
    auto forced = std::vector<int8_t>(n_vars, 0);

    auto force_lit = [&](int lit) -> bool {
        auto v = static_cast<std::size_t>(std::abs(lit) - 1);
        int8_t sign = lit > 0 ? 1 : -1;
        if (forced[v] == -sign) {
            return false; // contradiction
        }
        forced[v] = sign;
        return true;
    };

    for (auto const& cl : clauses) {
        if (cl.size() == 1 && !force_lit(cl[0])) {
            return PreprocessResult::UNSAT;
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;

        auto next = std::vector<std::vector<int>>{};
        next.reserve(clauses.size());

        for (auto& cl : clauses) {
            if (cl.size() == 1) {
                next.push_back(std::move(cl));
                continue;
            }

            bool satisfied = false;
            auto kept = std::vector<int>{};
            kept.reserve(cl.size());
            for (int lit : cl) {
                std::size_t v = static_cast<std::size_t>(std::abs(lit) - 1);
                int8_t sign = lit > 0 ? 1 : -1;
                if (forced[v] == sign) {
                    satisfied = true;
                    break;
                }
                if (forced[v] == -sign) {
                    continue; // drop falsified literal
                }
                kept.push_back(lit);
            }

            if (satisfied) {
                changed = true;
                continue;
            }

            if (kept.empty()) {
                return PreprocessResult::UNSAT;
            }

            if (kept.size() != cl.size()) {
                changed = true;
            }

            if (kept.size() == 1) {
                if (!force_lit(kept[0])) {
                    return PreprocessResult::UNSAT;
                }
                changed = true;
            }

            next.push_back(std::move(kept));
        }

        clauses = std::move(next);
    }

    // Pass C: flatten back into literals_flat / clause_offsets.
    literals_flat.clear();
    clause_offsets.clear();
    clause_offsets.push_back(0);
    for (auto const& cl : clauses) {
        literals_flat.insert(literals_flat.end(), cl.begin(), cl.end());
        clause_offsets.push_back(literals_flat.size());
    }
    n_clauses = clauses.size();

    return PreprocessResult::OK;
}
