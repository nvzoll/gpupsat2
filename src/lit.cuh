#pragma once

#include <cstddef>
#include <cstdint>

#define HOSTDEVICE __host__ __device__
#define HOST __host__
#define DEVICE __device__
#define GLOBAL __global__

#define INLINE __forceinline__

namespace cu = cuda::std;

using Var = std::uint32_t;

// Three-valued literal/assignment value. Stored in m_threadView.assign[var]
// and returned by Lit::polarity() and TwlPropagator::valueOf().
enum class LitVal : int8_t { U = -1, F = 0, T = 1 };

// Boolean literal — Minisat-style 2*var + sign encoding:
//   x = 2 * var_index + sign_bit
//   sign_bit == 0 → positive literal (asserts the variable TRUE)
//   sign_bit == 1 → negative literal (asserts the variable FALSE)
//
// This makes idx() (the watcher-bucket index) and operator~ (polarity flip) free.
struct Lit {
    int x;

    Lit() = default;
    HOSTDEVICE explicit Lit(int x_) : x{ x_ } {}
    HOSTDEVICE explicit Lit(Var v, bool sign) : x{ static_cast<int>(2 * v) + (sign ? 1 : 0) } {}

    HOSTDEVICE static Lit fromDimacs(int d) {
        Var v = static_cast<Var>(d > 0 ? d : -d) - 1;
        return Lit{ v, d < 0 };
    }

    HOSTDEVICE Var var() const { return static_cast<Var>(x) >> 1; }
    HOSTDEVICE bool sign() const { return (x & 1) != 0; }
    HOSTDEVICE LitVal polarity() const { return (x & 1) ? LitVal::F : LitVal::T; }
    HOSTDEVICE std::uint32_t idx() const { return static_cast<std::uint32_t>(x); }

    HOSTDEVICE Lit operator~() const { return Lit{ x ^ 1 }; }

    HOSTDEVICE int dimacs() const {
        int v = static_cast<int>(var()) + 1;
        return sign() ? -v : v;
    }

    HOSTDEVICE bool operator==(Lit o) const { return x == o.x; }
    HOSTDEVICE bool operator!=(Lit o) const { return x != o.x; }
};
