// Pure kinetic condensation. Energies in joules, except the two YAML
// binding parameters in kelvin. Shared by the CUDA and host checks.
#pragma once
#include "gas/species.hpp"
#include <cmath>

namespace dsmc::cluster {
using Velocity = Vec<double, 3>;
inline constexpr double pi = 3.14159265358979323846;
inline constexpr int bins = 8, pairs = 36;

DSMC_HD constexpr int bin(int n) {
    return n <= 1     ? 0
           : n < 4    ? 1
           : n < 16   ? 2
           : n < 64   ? 3
           : n < 256  ? 4
           : n < 1024 ? 5
           : n < 4096 ? 6
                      : 7;
}
DSMC_HD constexpr int lower(int b) {
    return b < 2 ? b + 1 : 1 << (2 * b - 2);
}
DSMC_HD constexpr int pair(int a, int b) {
    return a * (15 - a) / 2 + b;
} // a <= b
DSMC_HD constexpr double zeta(int n) {
    return n <= 1 ? 0 : n == 2 ? 4 : 6. * n - 9;
}
DSMC_HD inline double surface(int n) {
    return fmin(double(n), 4 * cbrt(double(n) * n));
}

enum class NucleationKernel : unsigned char { Tce, Cutoff, Regularized };

struct Model {
    bool on = false, tiered = false;
    bool nucleation = true, sticking = true, heat_transfer = true, dimer_dissoc = true;
    bool evaporation = true, coalescence = true;
    NucleationKernel nucleation_kernel = NucleationKernel::Tce;
    int max_size = 0;
    double m1 = 6.6335e-26, d_ref = 4.17e-10, T_ref = 273., omega = .81, r0 = 2.24e-10;
    double D2_K = 121., Einf_K = 930., nu0 = 1.8e12, kr_a = 1.1240e-42, kr_b = -.9493;
    double Ecut_factor = 2., ereg_factor = 1.;
    double Zc = 10., diss_gamma = .5, Ps0 = 1., alpha_s = 0., Pcoal = 1.;
    double alpha_int = 1., tier_hyst = .25, ema_alpha = .05;
    double tier_weights[bins] = {1., .1, .1, .01, .01, .001, .001, .001};
    // Bound oscillator parameters from SPARTA's Level 2B+ reference.
    double r_eq = 3.822e-10, nu2 = 9.20e11;

    DSMC_HD double weight(int b) const { return tiered ? tier_weights[b] : 1.; }
    DSMC_HD int target(int n, int old) const {
        const int b = bin(n);
        if (!tiered || n <= 1 || weight(b) <= weight(old)) return b;
        int first = old;
        while (first > 0 && weight(first - 1) == weight(old)) --first;
        return n > floor((1 - tier_hyst) * lower(first)) ? old : b;
    }
    DSMC_HD double D2() const { return D2_K * kBoltzmann; }
    DSMC_HD double bind(int n) const {
        if (n < 2) return 0;
        if (n == 2) return D2();
        const double beta = (Einf_K - D2_K) / (cbrt(4.) - 1.);
        return kBoltzmann * (Einf_K * (n - 1) - beta * (cbrt(double(n) * n) - 1));
    }
    DSMC_HD double removal(int n) const { return bind(n) - bind(n - 1); }
    DSMC_HD double release(int a, int b) const { return bind(a + b) - bind(a) - bind(b); }
    DSMC_HD double radius(int n) const { return n == 1 ? .5 * d_ref : r0 * cbrt(double(n)); }
    DSMC_HD double geometric(int a, int b) const {
        double r = radius(a) + radius(b);
        return pi * r * r;
    }
    DSMC_HD double evap_rate(int n, double e) const {
        if (!evaporation || n < 2) return 0;
        double d = removal(n);
        return e > d ? nu0 * surface(n) * pow(1 - d / e, .5 * zeta(n) - 1) : 0;
    }
    DSMC_HD double stick(int n, double er) const {
        if (!sticking || (max_size && n >= max_size)) return 0;
        return alpha_s == 0 ? Ps0 : Ps0 * exp(-alpha_s * er / removal(n + 1));
    }
    DSMC_HD double diss_shape(double ec) const {
        return dimer_dissoc && ec > D2() ? pow(1 - D2() / ec, diss_gamma) : 0.;
    }
    DSMC_HD double kr(double t) const { return kr_a * pow(t, kr_b); }
    DSMC_HD double keq(double t) const {
        const double x = D2_K / t;
        return sqrt(2 * pi) * r_eq * r_eq / nu2 * sqrt(2 * kBoltzmann * t / m1) * (expm1(x) - x);
    }
    DSMC_HD double kd(double t) const { return kr(t) / keq(t); }
    DSMC_HD double mean11(double t) const {
        return pi * d_ref * d_ref * sqrt(16 * kBoltzmann * T_ref / (pi * m1)) *
               pow(t / T_ref, 1 - omega);
    }
    DSMC_HD double mean21(double t) const {
        return geometric(2, 1) * sqrt(12 * kBoltzmann * t / (pi * m1));
    }
};

// Temperature-independent VHS and total collision energy (TCE) factors.
// For b <= -3/2 the unshifted integral diverges. The legacy kernel
// automatically switches to a normalized low-energy cutoff there.
struct Rates {
    double vhs, psi;
    Rates() = default;
    explicit Rates(const Model& m) {
        const double g = std::tgamma(2.5 - m.omega);
        vhs = pi * m.d_ref * m.d_ref * pow(4 * kBoltzmann * m.T_ref / m.m1, m.omega - .5) / g;
        psi = 0.;
        if (m.nucleation_kernel == NucleationKernel::Tce && m.kr_b > -1.5)
            psi = 2 * m.kr_a * g / (m.mean11(1.) * pow(kBoltzmann, m.kr_b + m.omega - 1) *
                                    std::tgamma(m.kr_b + 1.5));
    }
    DSMC_HD double rate11(const Model& m, double cr2) const {
        return cr2 > 0 ? vhs * pow(cr2, 1 - m.omega) : 0.;
    }
    template<NucleationKernel kernel>
    DSMC_HD double probability(const Model& m, double er, double density, double scale) const {
        if (!m.nucleation || m.max_size == 1) return 0;
        if constexpr (kernel == NucleationKernel::Tce) {
            if (er <= 0) return 0;
            if (m.kr_b > -1.5) return density * psi * pow(er, m.kr_b + m.omega - 1);
        }
        if constexpr (kernel == NucleationKernel::Regularized)
            return density * scale * pow(1 + er / (m.ereg_factor * m.D2()), m.kr_b + m.omega - 1);
        return er < m.Ecut_factor * m.D2() ? density * scale : 0.;
    }
    DSMC_HD double P_dim_raw(const Model& m, double er, double density, double scale) const {
        using K = NucleationKernel;
        switch (m.nucleation_kernel) {
        case K::Regularized: return probability<K::Regularized>(m, er, density, scale);
        case K::Cutoff: return probability<K::Cutoff>(m, er, density, scale);
        default: return probability<K::Tce>(m, er, density, scale);
        }
    }
};

// At equilibrium the dimensionless relative energy is Gamma(2) for a
// hard-sphere encounter, and the dimer energy is Gamma(2) truncated at x.
// Integrating over their sum x+z gives (x^2 z/2+x^3/6) exp(-z) /
// (exp(x)-1-x). Cancel the denominator against K_eq before quadrature.
// Thus <sigma g A(T) h(Ec)> = kr(T)/K_eq(T), independently of Zc.
inline double diss_scale(const Model& m, double t) {
    const double x = m.D2_K / t;
    double integral = 0;
    constexpr int steps = 256;
    constexpr double du = 8. / steps;
    for (int i = 1; i < steps; ++i) {
        const double u = i * du, z = u * u;
        integral += (i % 2 ? 4. : 2.) * 2 * u * exp(-z) * (x * x * (z / 2 + x / 6)) *
                    pow(z / (x + z), m.diss_gamma);
    }
    const double volume = sqrt(2 * pi) * m.r_eq * m.r_eq / m.nu2 * sqrt(2 * kBoltzmann * t / m.m1);
    return m.kr(t) / (m.mean21(t) * volume * (integral * du / 3));
}

// Positive series for the regularized lower incomplete gamma P(a,x).
DSMC_HD inline double cutoff_rate(const Model& m, double t) {
    const double a = 2.5 - m.omega, x = m.Ecut_factor * m.D2_K / t;
    double fraction = 1;
    if (x < 50) {
        double term = 1, sum = 1;
        for (int i = 1; i < 256 && term > sum * 1e-15; ++i) {
            term *= x / (a + i);
            sum += term;
        }
        fraction = sum * exp(a * log(x) - x - lgamma(a + 1));
    }
    return 2 * m.kr(t) / (m.mean11(t) * fraction);
}
} // namespace dsmc::cluster
