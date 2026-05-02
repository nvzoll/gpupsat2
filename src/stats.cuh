#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "lit.cuh"

// RAII scope timer. Accumulates SM-clock cycles elapsed between construct and
// destruct into the pointed-to u64. Two clock64() reads + a u64 add per scope;
// designed for inserting at the top of a hot function with many return paths.
//
// We use clock64() (raw SM cycle counter) rather than cuda::std::chrono — the
// chrono headers in this CUDA toolkit don't fully expose steady_clock on
// device. Cycles are convertible to ns on the host via cudaDeviceGetAttribute
// (cudaDevAttrClockRate); summary printer derives the wall-pct from there.
//
// __CUDA_ARCH__ guard: clock64() is a device intrinsic and the host compiler
// (MSVC) parses inline DEVICE bodies even when they're discarded for codegen.
class StatTimer {
public:
    DEVICE explicit StatTimer(std::uint64_t* acc) : m_acc{ acc } {
#ifdef __CUDA_ARCH__
        m_start = static_cast<std::uint64_t>(clock64());
#else
        m_start = 0;
#endif
    }

    DEVICE ~StatTimer() {
#ifdef __CUDA_ARCH__
        std::uint64_t end = static_cast<std::uint64_t>(clock64());
        *m_acc += end - m_start;
#endif
    }

    StatTimer(StatTimer const&) = delete;
    StatTimer& operator=(StatTimer const&) = delete;

private:
    std::uint64_t m_start;
    std::uint64_t* m_acc;
};
