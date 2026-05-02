#pragma once

#include <cstdint>

struct SolverConfig {
    struct Restart {
        std::uint32_t initialBudget = 100;
        float growthFactor = 1.5f;
    } restart;

    struct Twl {
        float vsidsMult = 1e-30f;
        float vsidsThreshold = 1e30f;
        float vsidsDecay = 0.95f;
        std::uint16_t glueLbdThreshold = 2;
    } twl;

    struct Cdcl {
        std::uint32_t maxLearnedClauses = 65536;
        std::uint32_t maxLearnedLits = 0;
        std::uint32_t mllAutoRatioNum = 3;
        std::uint32_t mllAutoRatioDen = 2;
        std::uint32_t mllAutoMinAvg = 2;
        std::uint32_t learnedPadFloor = 4;
        // Per-thread conflict cap. 0 = unlimited (default). When non-zero,
        // mainLoop returns VERDICT_UNDEF once the thread's conflict count hits
        // the cap. Useful as an escape hatch on instances that don't terminate
        // (e.g. provably exponential ones), so stats can be captured.
        std::uint64_t maxConflicts = 0;
    } cdcl;

    struct Rng {
        float activityInitMin = 0.0f;
        float activityInitMax = 1e-6f;
    } rng;
};

struct ConfigLoadOptions {
    bool quiet = false;
    bool requirePresent = false;
};

SolverConfig loadSolverConfig(const char* path, ConfigLoadOptions const& opts);
