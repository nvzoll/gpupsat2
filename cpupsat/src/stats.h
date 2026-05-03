#pragma once

#include <chrono>
#include <cstdint>

// RAII scope timer. Accumulates wall-clock nanoseconds elapsed between
// construct and destruct into the pointed-to u64. Designed for inserting at
// the top of a hot function with many return paths.
//
// On the GPU port this used the SM cycle counter (clock64()); on CPU we
// substitute steady_clock and store ns directly. The summary printer in
// main.cpp consumes ns rather than cycles.
class StatTimer {
public:
    explicit StatTimer(std::uint64_t* acc)
        : m_acc{ acc }
        , m_start{ std::chrono::steady_clock::now() }
    {}

    ~StatTimer() {
        auto end = std::chrono::steady_clock::now();
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - m_start).count();
        *m_acc += static_cast<std::uint64_t>(ns);
    }

    StatTimer(StatTimer const&) = delete;
    StatTimer& operator=(StatTimer const&) = delete;

private:
    std::uint64_t* m_acc;
    std::chrono::steady_clock::time_point m_start;
};
