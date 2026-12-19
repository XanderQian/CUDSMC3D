// math/RandomNumberGenerator.hpp — deterministic PCG32 RNG with strong
// splitmix64 seeding and canonical probability distribution samplers.
// Shared between host (C++23) and device (CUDA C++20).
#pragma once

#include "math/Vector.hpp"
#include <cmath>
#include <cstdint>

namespace dsmc::math {

/// PCG-XSH-RR 32-bit PRNG. Cheap, deterministic, lazily seeded per use-site.
/// Strong splitmix64 mixing of (seedValue, streamId, offset) ensures no two
/// pairs with equal XOR ever produce identical streams.
struct Pcg32Generator {
    std::uint64_t state{};
    std::uint64_t increment{};

    DSMC_HD void seed(std::uint64_t seedValue, std::uint64_t streamId,
                      std::uint64_t offset) noexcept {
        std::uint64_t mixed = seedValue
                            + 0x9E3779B97F4A7C15ULL * (streamId + 1)
                            + 0xD1B54A32D192ED03ULL * (offset + 1);
        mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
        mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
        state = mixed ^ (mixed >> 31);
        increment = ((state ^ (state >> 32)) << 1u) | 1u;
        nextUInt32();
    }

    DSMC_HD std::uint32_t nextUInt32() noexcept {
        const std::uint64_t old = state;
        state = old * 6364136223846793005ULL + increment;
        const std::uint32_t xorshifted =
            static_cast<std::uint32_t>(((old >> 18u) ^ old) >> 27u);
        const std::uint32_t rotation = static_cast<std::uint32_t>(old >> 59u);
        return (xorshifted >> rotation) | (xorshifted << ((32u - rotation) & 31u));
    }

    /// Uniform float in [0, 1).
    DSMC_HD float uniform() noexcept { return static_cast<float>(nextUInt32()) * 0x1.0p-32f; }

    /// Uniform double in open interval (0, 1).
    DSMC_HD double uniformOpen() noexcept { return (nextUInt32() + 0.5) * 0x1p-32; }

    /// Uniform integer in [0, bound).
    DSMC_HD int uniformIndex(int bound) noexcept {
#ifdef __CUDA_ARCH__
        return static_cast<int>(__umulhi(nextUInt32(), static_cast<unsigned>(bound)));
#else
        return static_cast<int>((static_cast<std::uint64_t>(nextUInt32()) *
                                 static_cast<std::uint64_t>(bound)) >> 32u);
#endif
    }

    /// Bernoulli trial with probability p.
    DSMC_HD bool bernoulli(double probability) noexcept {
        return probability >= 1.0 || (probability > 0.0 && uniformOpen() < probability);
    }

    /// Isotropic unit vector on S^2.
    DSMC_HD Vector3d sampleUnitDirection() noexcept {
        const double z = 2.0 * uniformOpen() - 1.0;
        const double radial = sqrt(1.0 - z * z);
        const double phi = 2.0 * uniformOpen();
#ifdef __CUDA_ARCH__
        double sinPhi, cosPhi;
        sincospi(phi, &sinPhi, &cosPhi);
#else
        const double sinPhi = sin(pi * phi);
        const double cosPhi = cos(pi * phi);
#endif
        return {radial * cosPhi, radial * sinPhi, z};
    }

    /// Standard normal variate via Box–Muller.
    DSMC_HD double sampleGaussian() noexcept {
        const double u1 = uniformOpen();
        const double u2 = uniformOpen();
#ifdef __CUDA_ARCH__
        return sqrt(-2.0 * log(u1)) * cospi(2.0 * u2);
#else
        return sqrt(-2.0 * log(u1)) * cos(2.0 * pi * u2);
#endif
    }

    /// Marsaglia–Tsang Gamma(shape, 1) variate with shape lifting for shape < 1.
    DSMC_HD double sampleGamma(double shape) noexcept {
        if (shape == 1.0) return -log(uniformOpen());
        const double scale = shape < 1.0 ? pow(uniformOpen(), 1.0 / shape) : 1.0;
        const double d = shape + (shape < 1.0 ? 1.0 : 0.0) - 1.0 / 3.0;
        const double c = 1.0 / sqrt(9.0 * d);
        for (;;) {
            const double x = sampleGaussian();
            double v = 1.0 + c * x;
            if (v <= 0.0) continue;
            v = v * v * v;
            const double u = uniformOpen();
            if (u < 1.0 - 0.0331 * x * x * x * x || log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) {
                return scale * d * v;
            }
        }
    }

    /// Complement of the product of independent Beta(b, 1) and Beta(b+1, 1) variates.
    DSMC_HD double sampleBeta2(double b) noexcept {
        const double u = uniformOpen();
        const double v = uniformOpen();
        return -expm1(log(u) / b + log(v) / (b + 1.0));
    }

    /// Beta(a, b) variate with closed-form fast paths for a = 1 and a = 2.
    DSMC_HD double sampleBeta(double a, double b) noexcept {
        if (a == 1.0) return 1.0 - pow(uniformOpen(), 1.0 / b);
        if (a == 2.0) return sampleBeta2(b);
        const double y = sampleGamma(a);
        return y / (y + sampleGamma(b));
    }

    /// Truncated Beta(halfDof, 2) energy draw on [0, min(total, limit)].
    DSMC_HD double sampleBoundBetaMode(double total, double limit, double halfDof) noexcept {
        if (total <= 0.0) return 0.0;
        const double top = fmin(1.0, limit / total);
        const double fraction = bernoulli(top / (1.0 + halfDof * (1.0 - top)))
                                    ? (1.0 - sampleBeta2(halfDof))
                                    : pow(uniformOpen(), 1.0 / halfDof);
        return fraction * fmin(total, limit);
    }

    /// Truncated Beta(2, 2) rejection draw on [0, min(total, limit)].
    DSMC_HD double sampleBoundEnergy(double total, double limit) noexcept {
        const double top = fmin(1.0, limit / total);
        const double peak = fmin(0.5, top);
        double x;
        do {
            x = top * uniformOpen();
        } while (uniformOpen() * peak * (1.0 - peak) > x * (1.0 - x));
        return x * total;
    }
};

} // namespace dsmc::math
