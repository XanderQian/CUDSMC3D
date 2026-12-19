// math/Vector.hpp — fixed-size mathematical vector usable on host (C++23)
// and device (CUDA C++20).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#  include <cuda_runtime.h>
#  define DSMC_HD __host__ __device__
#else
#  define DSMC_HD
#endif

namespace dsmc::math {

inline constexpr double pi = 3.14159265358979323846;

template <typename Scalar, std::size_t Dimension>
struct Vector {
    Scalar data[Dimension];

    DSMC_HD constexpr Scalar& operator[](std::size_t index) noexcept { return data[index]; }
    DSMC_HD constexpr const Scalar& operator[](std::size_t index) const noexcept { return data[index]; }

    DSMC_HD constexpr Vector operator+(const Vector& other) const noexcept {
        Vector result{};
        for (std::size_t i = 0; i < Dimension; ++i) result[i] = data[i] + other[i];
        return result;
    }
    DSMC_HD constexpr Vector operator-(const Vector& other) const noexcept {
        Vector result{};
        for (std::size_t i = 0; i < Dimension; ++i) result[i] = data[i] - other[i];
        return result;
    }
    DSMC_HD constexpr Vector operator-() const noexcept {
        Vector result{};
        for (std::size_t i = 0; i < Dimension; ++i) result[i] = -data[i];
        return result;
    }
    DSMC_HD constexpr Vector operator*(Scalar scale) const noexcept {
        Vector result{};
        for (std::size_t i = 0; i < Dimension; ++i) result[i] = data[i] * scale;
        return result;
    }
    DSMC_HD constexpr Vector operator/(Scalar scale) const noexcept {
        Vector result{};
        for (std::size_t i = 0; i < Dimension; ++i) result[i] = data[i] / scale;
        return result;
    }
    DSMC_HD constexpr Vector& operator+=(const Vector& other) noexcept {
        for (std::size_t i = 0; i < Dimension; ++i) data[i] += other[i];
        return *this;
    }
    DSMC_HD constexpr Vector& operator-=(const Vector& other) noexcept {
        for (std::size_t i = 0; i < Dimension; ++i) data[i] -= other[i];
        return *this;
    }
    DSMC_HD constexpr Vector& operator*=(Scalar scale) noexcept {
        for (std::size_t i = 0; i < Dimension; ++i) data[i] *= scale;
        return *this;
    }

    DSMC_HD constexpr Scalar dot(const Vector& other) const noexcept {
        Scalar sum = 0;
        for (std::size_t i = 0; i < Dimension; ++i) sum += data[i] * other[i];
        return sum;
    }
    DSMC_HD constexpr Scalar normSquared() const noexcept { return dot(*this); }
    DSMC_HD Scalar norm() const noexcept { return std::sqrt(normSquared()); }

    DSMC_HD constexpr Vector cross(const Vector& other) const noexcept
        requires(Dimension == 3)
    {
        return {data[1] * other[2] - data[2] * other[1],
                data[2] * other[0] - data[0] * other[2],
                data[0] * other[1] - data[1] * other[0]};
    }
};

template <typename Scalar, std::size_t Dimension>
DSMC_HD constexpr Vector<Scalar, Dimension> operator*(Scalar scale,
                                                      const Vector<Scalar, Dimension>& vector) noexcept {
    return vector * scale;
}

template <typename Scalar>
using Vector3 = Vector<Scalar, 3>;

using Vector3f = Vector<float, 3>;
using Vector3d = Vector<double, 3>;

} // namespace dsmc::math
