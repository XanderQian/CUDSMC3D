// numerics/PrecisionTypes.hpp — scalar precision aliases, face indexing, and
// compile-time index folding. Shared between host (C++23) and device (CUDA C++20).
#pragma once

#include "math/Vector.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace dsmc {

using Real  = double;        ///< physical quantities
using VReal = float;         ///< particle coordinates and velocities
using Index = std::int32_t;  ///< rank-local cell and particle indices
using Count = std::int64_t;  ///< global counts

inline constexpr std::size_t velocityDimension = 3;
inline constexpr std::size_t faceCount = 2 * velocityDimension;

// Face indexing convention: face = 2 * axis + side (side 0 = low, 1 = high).
DSMC_HD constexpr std::size_t faceAxis(std::size_t face) noexcept { return face >> 1; }
DSMC_HD constexpr int faceSide(std::size_t face) noexcept { return (face & 1u) ? 1 : -1; }
DSMC_HD constexpr std::size_t faceIndex(std::size_t axis, int side) noexcept {
    return 2 * axis + (side > 0 ? 1u : 0u);
}

/// Fold callable over compile-time indices 0..N-1 as std::integral_constant args.
template <std::size_t N, typename Callable>
DSMC_HD constexpr void forEachIndex(Callable&& callable) {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (callable(std::integral_constant<std::size_t, I>{}), ...);
    }(std::make_index_sequence<N>{});
}

} // namespace dsmc
