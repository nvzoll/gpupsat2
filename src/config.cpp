#include "config.cuh"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include <toml++/toml.hpp>

namespace {

    void warn(ConfigLoadOptions const& opts, std::string const& msg)
    {
        if (!opts.quiet) {
            std::fprintf(stderr, "config: %s\n", msg.c_str());
        }
    }

    template <typename T>
    void readScalar(toml::table const& tbl, const char* section, const char* key, T& out, ConfigLoadOptions const& opts)
    {
        auto sec = tbl[section];
        if (!sec.is_table()) {
            return;
        }
        auto node = sec[key];
        if (!node) {
            return;
        }

        if constexpr (std::is_floating_point_v<T>) {
            if (auto v = node.value<double>()) {
                out = static_cast<T>(*v);
                return;
            }
        }
        else {
            if (auto v = node.value<std::int64_t>()) {
                out = static_cast<T>(*v);
                return;
            }
        }

        warn(opts, std::string{ "key [" } + section + "]." + key + " has wrong type, using default");
    }

} // namespace

SolverConfig loadSolverConfig(const char* path, ConfigLoadOptions const& opts)
{
    SolverConfig cfg{};

    if (path == nullptr || *path == '\0') {
        return cfg;
    }

    std::error_code ec;
    bool exists = std::filesystem::exists(path, ec);

    if (!exists) {
        if (opts.requirePresent) {
            std::fprintf(stderr, "config: file not found: %s\n", path);
            std::exit(2);
        }
        warn(opts, std::string{ "file not found, using defaults: " } + path);
        return cfg;
    }

    toml::table tbl;
    try {
        tbl = toml::parse_file(path);
    }
    catch (toml::parse_error const& e) {
        std::fprintf(stderr, "config: parse error in %s: %s\n", path, e.description().data());
        std::exit(2);
    }

    readScalar(tbl, "restart", "initial_budget", cfg.restart.initialBudget, opts);
    readScalar(tbl, "restart", "growth_factor", cfg.restart.growthFactor, opts);

    readScalar(tbl, "twl", "vsids_mult", cfg.twl.vsidsMult, opts);
    readScalar(tbl, "twl", "vsids_threshold", cfg.twl.vsidsThreshold, opts);
    readScalar(tbl, "twl", "vsids_decay", cfg.twl.vsidsDecay, opts);
    readScalar(tbl, "twl", "glue_lbd_threshold", cfg.twl.glueLbdThreshold, opts);

    readScalar(tbl, "cdcl", "max_learned_clauses", cfg.cdcl.maxLearnedClauses, opts);
    readScalar(tbl, "cdcl", "max_learned_lits", cfg.cdcl.maxLearnedLits, opts);
    readScalar(tbl, "cdcl", "mll_auto_ratio_num", cfg.cdcl.mllAutoRatioNum, opts);
    readScalar(tbl, "cdcl", "mll_auto_ratio_den", cfg.cdcl.mllAutoRatioDen, opts);
    readScalar(tbl, "cdcl", "mll_auto_min_avg", cfg.cdcl.mllAutoMinAvg, opts);
    readScalar(tbl, "cdcl", "learned_pad_floor", cfg.cdcl.learnedPadFloor, opts);
    readScalar(tbl, "cdcl", "max_conflicts", cfg.cdcl.maxConflicts, opts);

    readScalar(tbl, "rng", "activity_init_min", cfg.rng.activityInitMin, opts);
    readScalar(tbl, "rng", "activity_init_max", cfg.rng.activityInitMax, opts);

    return cfg;
}
