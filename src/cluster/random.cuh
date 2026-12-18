#pragma once
#include "device/pcg.cuh"
#include "cluster/model.hpp"
#include "particle/particle.hpp"

namespace dsmc::cluster {
// Marsaglia-Tsang with shape lifting for fractional modes.
__device__ inline double gamma_sample(Pcg& rng, double shape) {
    auto uniform = [&]() { return (rng.next() + .5) * 0x1p-32; };
    if (shape == 1) return -log(uniform());
    double scale = shape < 1 ? pow(uniform(), 1 / shape) : 1.;
    double d = shape + (shape < 1) - 1. / 3, c = 1 / sqrt(9 * d);
    for (;;) {
        double x = sqrt(-2 * log(uniform())) * cospi(2 * uniform());
        double v = 1 + c * x;
        if (v <= 0) continue;
        v = v * v * v;
        double u = uniform();
        if (u < 1 - .0331 * x * x * x * x || log(u) < .5 * x * x + d * (1 - v + log(v)))
            return scale * d * v;
    }
}

__device__ inline double thermal_modes(Particle& p, const SpeciesParams& sp, Pcg& rng, double t) {
    double er = sp.zeta_rot ? gamma_sample(rng, .5 * sp.zeta_rot) * kBoltzmann * t : 0.;
    double ev = sp.zeta_vib ? gamma_sample(rng, .5 * sp.zeta_vib) * kBoltzmann * t : 0.;
    p.e_rot = float(er);
    p.e_vib = float(ev);
    return er + ev;
}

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
    __device__ double beta(double a, double b) {
        if (a == 1.) return 1 - pow(open(), 1 / b);
        if (a == 2.) return beta2(b);
        double y = gamma_sample(*this, a);
        return y / (y + gamma_sample(*this, b));
    }
    // Truncated Beta(h,2) on [0,top]. After rescaling, its density is
    // proportional to y^(h-1) [(1-top) + top*(1-y)].
    __device__ double bound_mode(double total, double limit, double h) {
        if (total <= 0) return 0.;
        double top = fmin(1., limit / total);
        double f = test(top / (1 + h * (1 - top))) ? 1 - beta2(h) : pow(open(), 1 / h);
        return f * fmin(total, limit);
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
