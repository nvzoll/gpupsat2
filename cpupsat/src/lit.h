#pragma once

#include <cstddef>
#include <cstdint>

using Var = std::uint32_t;

enum class LitVal : int8_t { U = -1, F = 0, T = 1 };

// Boolean literal — Minisat-style 2*var + sign encoding:
//   x = 2 * var_index + sign_bit
//   sign_bit == 0 → positive literal
//   sign_bit == 1 → negative literal
struct Lit {
    int x;

    Lit() = default;
    explicit Lit(int x_) : x{ x_ } {}
    explicit Lit(Var v, bool sign) : x{ static_cast<int>(2 * v) + (sign ? 1 : 0) } {}

    static Lit fromDimacs(int d) {
        Var v = static_cast<Var>(d > 0 ? d : -d) - 1;
        return Lit{ v, d < 0 };
    }

    Var var() const { return static_cast<Var>(x) >> 1; }
    bool sign() const { return (x & 1) != 0; }
    LitVal polarity() const { return (x & 1) ? LitVal::F : LitVal::T; }
    std::uint32_t idx() const { return static_cast<std::uint32_t>(x); }

    Lit operator~() const { return Lit{ x ^ 1 }; }

    int dimacs() const {
        int v = static_cast<int>(var()) + 1;
        return sign() ? -v : v;
    }

    bool operator==(Lit o) const { return x == o.x; }
    bool operator!=(Lit o) const { return x != o.x; }
};
