#include "cnf.h"

#include <cctype>
#include <cstdlib>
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
