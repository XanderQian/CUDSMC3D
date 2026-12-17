// core/types.hpp — scalar aliases, fixed-size vector, compile-time helpers.
// Shared between host (C++23) and device (CUDA C++20): must remain valid C++20.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#  include <cuda_runtime.h>
#  define DSMC_HD __host__ __device__
#else
#  define DSMC_HD
#endif

namespace dsmc {

using Real    = double;          // physical quantities
using VReal   = float;           // particle state (single precision is standard for DSMC)
using Index   = std::int32_t;    // local indices (cells / particles per rank)
using Count   = std::int64_t;    // global counts

inline constexpr std::size_t Dim = 3;    // three velocity components in both geometries
inline constexpr std::size_t n_faces = 2 * Dim;   // 6

// ---------------------------------------------------------------------------
// Vec<T, N>: minimal fixed-size vector usable on host and device.
// ---------------------------------------------------------------------------
template <typename T, std::size_t N>
struct Vec {
    T data[N];

    DSMC_HD constexpr T& operator[](std::size_t i) noexcept { return data[i]; }
    DSMC_HD constexpr const T& operator[](std::size_t i) const noexcept { return data[i]; }

    DSMC_HD constexpr Vec operator+(const Vec& o) const { Vec r; for (std::size_t i = 0; i < N; ++i) r[i] = data[i] + o[i]; return r; }
    DSMC_HD constexpr Vec operator-(const Vec& o) const { Vec r; for (std::size_t i = 0; i < N; ++i) r[i] = data[i] - o[i]; return r; }
    DSMC_HD constexpr Vec operator*(T s)           const { Vec r; for (std::size_t i = 0; i < N; ++i) r[i] = data[i] * s;      return r; }
    DSMC_HD constexpr Vec operator/(T s)           const { Vec r; for (std::size_t i = 0; i < N; ++i) r[i] = data[i] / s;      return r; }
    DSMC_HD constexpr Vec& operator+=(const Vec& o)      { for (std::size_t i = 0; i < N; ++i) data[i] += o[i]; return *this; }
    DSMC_HD constexpr Vec& operator-=(const Vec& o)      { for (std::size_t i = 0; i < N; ++i) data[i] -= o[i]; return *this; }
    DSMC_HD constexpr Vec& operator*=(T s)               { for (std::size_t i = 0; i < N; ++i) data[i] *= s;   return *this; }

    DSMC_HD constexpr T dot(const Vec& o) const { T s = 0; for (std::size_t i = 0; i < N; ++i) s += data[i] * o[i]; return s; }
    DSMC_HD constexpr T norm2() const { return dot(*this); }
};

template <typename T, std::size_t N>
DSMC_HD constexpr Vec<T, N> operator*(T s, const Vec<T, N>& v) { return v * s; }

// ---------------------------------------------------------------------------
// Face helpers.  Face id convention: face = 2*axis + side (side 0=lo, 1=hi).
// ---------------------------------------------------------------------------
DSMC_HD constexpr std::size_t face_axis(std::size_t f) { return f >> 1; }
DSMC_HD constexpr int         face_side(std::size_t f) { return (f & 1) ? 1 : -1; }
DSMC_HD constexpr std::size_t face_id(std::size_t axis, int side) {
    return 2 * axis + (side > 0 ? 1 : 0);
}

/// Fold f over compile-time indices 0..N-1 (std::integral_constant args).
template <std::size_t N, typename F>
DSMC_HD constexpr void for_each_index(F&& f) {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (f(std::integral_constant<std::size_t, I>{}), ...);
    }(std::make_index_sequence<N>{});
}

} // namespace dsmc
