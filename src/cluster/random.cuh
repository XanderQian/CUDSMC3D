#pragma once
#include "device/pcg.cuh"
#include "cluster/model.hpp"

namespace dsmc::cluster {
struct Random : Pcg {
    __device__ Random(std::uint64_t s, int cell, int step, int pass) {
        seed(s, cell, 16ULL * step + pass);
    }
    __device__ double open() { return (next() + .5) * 0x1p-32; }
    __device__ int pick(int n) { return __umulhi(next(), unsigned(n)); }
    __device__ bool test(double p) { return p >= 1 || (p > 0 && open() < p); }
    __device__ Velocity direction() {
        double z = 2 * open() - 1, r = sqrt(1 - z * z), s, c;
        sincospi(2 * open(), &s, &c);
        return {r * c, r * s, z};
    }
    // Complement of the product of independent Beta(b,1), Beta(b+1,1).
    __device__ double beta2(double b) {
        double u = open(), v = open();
        return -expm1(log(u) / b + log(v) / (b + 1));
    }
    __device__ double bound(double total, double limit) {
        const double top = fmin(1., limit / total), peak = fmin(.5, top);
        double x;
        do {
            x = top * open();
        } while (open() * peak * (1 - peak) > x * (1 - x));
        return x * total;
    }
};

// Marsaglia-Tsang gamma variate. All cluster shapes are >= 2.
__device__ inline double wall_internal(Pcg& rng, int n, double e, double t, double alpha) {
    if (n < 2 || alpha <= 0 || (alpha < 1 && rng.uniform() >= alpha)) return e;
    const double d = .5 * zeta(n) - 1. / 3, c = 1 / sqrt(9 * d);
    for (;;) {
        double a = (rng.next() + .5) * 0x1p-32;
        double x = sqrt(-2 * log(a)) * cospi(2 * (rng.next() + .5) * 0x1p-32);
        double v = 1 + c * x;
        if (v <= 0) continue;
        v = v * v * v;
        double u = (rng.next() + .5) * 0x1p-32;
        if (u < 1 - .0331 * x * x * x * x || log(u) < .5 * x * x + d * (1 - v + log(v)))
            return d * v * kBoltzmann * t;
    }
}
} // namespace dsmc::cluster
