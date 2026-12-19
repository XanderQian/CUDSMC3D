// math/SpecialFunctions.hpp — special functions, quadrature, and interpolation
// shared between host (C++23) and device (CUDA C++20).
#pragma once

#include "math/Vector.hpp"
#include <cmath>
#include <cstddef>

namespace dsmc::math {

/// Regularized lower incomplete gamma ratio P(shape, x) = gamma(shape, x) / Gamma(shape)
/// via positive series expansion (accurate for x < 50; saturates smoothly to 1 above).
DSMC_HD inline double regularizedLowerGamma(double shape, double x) noexcept {
    if (x <= 0.0) return 0.0;
    if (x >= 50.0) return 1.0;
    double term = 1.0;
    double sum = 1.0;
    for (int i = 1; i < 256 && term > sum * 1e-15; ++i) {
        term *= x / (shape + i);
        sum += term;
    }
    return sum * exp(shape * log(x) - x - lgamma(shape + 1.0));
}

/// Logarithm of the normalized bound-mode partition function:
///   J(h, x) = h * integral_0^1 u^(h-1) exp(-x u) du
/// Switches between positive series (lower tail) and complete Gamma limit (upper tail).
DSMC_HD inline double logBoundPartition(double halfDof, double barrierOverKt) noexcept {
    if (barrierOverKt > halfDof + 12.0 * sqrt(halfDof) + 48.0) {
        return lgamma(halfDof + 1.0) - halfDof * log(barrierOverKt);
    }
    double term = 1.0;
    double sum = 1.0;
    for (int i = 1; term > 1e-16 * sum; ++i) {
        term *= barrierOverKt / (halfDof + i);
        sum += term;
    }
    return log(sum) - barrierOverKt;
}

/// Composite Simpson quadrature over (lower, upper) with an even number of steps.
template <typename Integrand>
DSMC_HD inline double simpsonQuadrature(double lower, double upper, int steps, Integrand&& integrand) noexcept {
    const double stepSize = (upper - lower) / steps;
    double accumulator = 0.0;
    for (int i = 1; i < steps; ++i) {
        const double weight = (i % 2) ? 4.0 : 2.0;
        accumulator += weight * integrand(lower + i * stepSize);
    }
    return accumulator * stepSize / 3.0;
}

/// Clamped linear interpolation over a uniformly spaced table of length `count`.
template <typename Table>
DSMC_HD inline double linearTableInterpolate(double x, double xMin, double xMax,
                                             int count, const Table& table) noexcept {
    const double position = (x - xMin) / (xMax - xMin) * (count - 1);
    const double clamped = position < 0.0 ? 0.0 : (position > count - 1 ? count - 1 : position);
    const int index = static_cast<int>(clamped) < count - 2 ? static_cast<int>(clamped) : count - 2;
    const double fraction = clamped - index;
    return table[index] + fraction * (table[index + 1] - table[index]);
}

} // namespace dsmc::math
