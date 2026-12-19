// Microscopic kinetic condensation. Energies in joules, except the two YAML
// binding parameters in kelvin. Shared by the CUDA and host checks.
#pragma once
#include "kinetics/GasSpecies.hpp"
#include "math/SpecialFunctions.hpp"
#include <cmath>

namespace dsmc::cluster {
using Velocity = math::Vector<double, 3>;
inline constexpr double pi = math::pi;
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

// Keep the original kernel argument and arithmetic for the single-species
// default. Extended kinetics is dispatched once per step on the host.
struct MonatomicClusterParameters {
    bool tiered = false;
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

enum class BindingEnergyModel : unsigned char { Drop, BykovTable };
enum class StickingProbabilityModel : unsigned char { Exp, ZhongTable };

// Bykov, Fyodorov & Gorbachev, Phys. Fluids 36, 087134 (2024).
namespace bykov {
inline constexpr double solid_bulk = 12.79e-21, liquid_bulk = 10.83e-21;
inline constexpr double dimer = 1.98e-21;

// Table II solid removal energies in 1e-21 J. Accumulate once, at compile time.
constexpr auto solid_table() {
    constexpr double e[] = {0,    0,    1.98, 3.96, 5.94, 6.08, 6.89, 7.50,
                            6.36, 8.28, 8.25, 8.27, 9.86, 12.2, 10.4, 10.5};
    std::array<double, 16> sum{};
    for (int g = 2; g <= 15; ++g)
        sum[g] = sum[g - 1] + e[g];
    return sum;
}
// Dynamically indexed local constexpr arrays materialize per-thread
// stack frames under nvcc. Keep a single copy in device constant memory.
#ifdef __CUDA_ARCH__
#define DSMC_BYKOV_TABLE static __device__ __constant__
#else
#define DSMC_BYKOV_TABLE inline constexpr
#endif
DSMC_BYKOV_TABLE auto solid = solid_table();
DSMC_BYKOV_TABLE double liquid[] = {0,    0,    1.98, 3.37, 5.05, 5.17, 5.86, 6.37,
                                    5.41, 7.06, 7.01, 7.03, 8.38, 8.83, 8.90, 8.95};
DSMC_BYKOV_TABLE double prob[] = {0,   0,   .06, .075, .10,  .16,  .30,  .50,
                                  .67, .75, .80, .833, .857, .876, .891, .90};
#undef DSMC_BYKOV_TABLE

DSMC_HD inline double binding(int n) {
    if (n < 2) return 0;
    if (n <= 15) return solid[n] * 1.e-21;
    // A3 telescopes. Replace the g=19 term by the bulk value, retaining
    // its increment at every larger size, including the smooth tail.
    double area = pow(n - 1., .6) - pow(14., .6);
    if (n >= 19) area -= pow(18., .6) - pow(17., .6);
    return solid[15] * 1.e-21 + (n - 15) * solid_bulk - (solid_bulk - dimer) * area;
}

DSMC_HD inline double liquid_energy(int n) {
    if (n <= 15) return 1.e-21 * liquid[n];
    // Liquid has no magic-number correction.
    return liquid_bulk - (liquid_bulk - .85 * dimer) * (pow(n - 1., .6) - pow(n - 2., .6));
}
DSMC_HD constexpr double melting(int n) {
    return n < 13 ? 20. : 35. + .069 * ((n > 100 ? 100 : n) - 13);
}
DSMC_HD inline double sticking(int n) {
    return n < 15 ? prob[n] : .90;
}
} // namespace bykov

struct ClusterPhysicsModel : MonatomicClusterParameters {
    bool on = false;
    BindingEnergyModel binding_model = BindingEnergyModel::Drop;
    StickingProbabilityModel sticking_model = StickingProbabilityModel::Exp;
    bool phase_state = false;
    int three_body_max_size = 2, condensable_species = 0;
    double carrier_efficiency = 1., r_offset = 0.;

    bool extended() const {
        return three_body_max_size > 2 || binding_model != BindingEnergyModel::Drop ||
               sticking_model != StickingProbabilityModel::Exp || phase_state || r_offset != 0;
    }
    DSMC_HD bool tabulated() const { return binding_model == BindingEnergyModel::BykovTable; }
    DSMC_HD double D2() const { return tabulated() ? bykov::dimer : MonatomicClusterParameters::D2(); }
    // The legacy normalizers take the threshold in kelvin.
    MonatomicClusterParameters base() const {
        MonatomicClusterParameters m = *this;
        if (tabulated()) m.D2_K = D2() / kBoltzmann;
        return m;
    }
    DSMC_HD double bind(int n) const {
        return tabulated() ? bykov::binding(n) : MonatomicClusterParameters::bind(n);
    }
    DSMC_HD double removal(int n) const { return bind(n) - bind(n - 1); }
    DSMC_HD double release(int a, int b) const { return bind(a + b) - bind(a) - bind(b); }
    DSMC_HD double radius(int n) const { return MonatomicClusterParameters::radius(n) + (n > 1 ? r_offset : 0.); }
    DSMC_HD double geometric(int a, int b) const {
        double r = radius(a) + radius(b);
        return pi * r * r;
    }
    DSMC_HD double mean21(double t) const {
        return geometric(2, 1) * sqrt(12 * kBoltzmann * t / (pi * m1));
    }
    DSMC_HD bool liquid(int n, double e) const {
        return phase_state && n > 2 && 2 * e > zeta(n) * kBoltzmann * bykov::melting(n);
    }
    DSMC_HD double barrier(int n, bool melt) const {
        if (!melt) return removal(n);
        return tabulated() ? bykov::liquid_energy(n) : .85 * removal(n);
    }
    // K_C = n_A n_(g-1) / n_g (m^-3), the inverse of K_eq. Eqs. 7, 8,
    // 12, A1 and A2. w*kT ln(T) contributes T^w exactly once.
    DSMC_HD double log_kc(int g, double t, bool melt) const {
        if (g == 2) {
            if (three_body_max_size == 2 && !tabulated()) {
                double x = D2_K / t;
                if (x < 50) return -log(MonatomicClusterParameters::keq(t));
                // Preserve the reverse flux when exp(x) would overflow.
                double volume = sqrt(2 * pi) * r_eq * r_eq / nu2 * sqrt(2 * kBoltzmann * t / m1);
                return -x - log(volume);
            }
            return 63.49088 + .4139 * log(t) - D2() / (kBoltzmann * t);
        }
        const double log_p0 = melt ? 19.985021 : 18.16779;
        const double w = melt ? .11884 : .94225;
        return log_p0 - log(kBoltzmann) + (w - 1) * log(t) - barrier(g, melt) / (kBoltzmann * t);
    }
    DSMC_HD double kc(int g, double t, bool melt) const { return exp(log_kc(g, t, melt)); }
    DSMC_HD double keq(double t) const {
        if (three_body_max_size == 2 && !tabulated()) return MonatomicClusterParameters::keq(t);
        return 1 / kc(2, t, false);
    }
    DSMC_HD double kd(double t) const { return kr(t) / keq(t); }
    DSMC_HD double kappa(int g) const {
        if (g == 2) return 1.;
        double ratio = (radius(1) + radius(g - 1)) / (2 * radius(2));
        return ratio * ratio * pow(2. * (g - 1) / g, -kr_b);
    }
    DSMC_HD double stick(int n, double er) const {
        if (!sticking || n < three_body_max_size || (max_size && n >= max_size)) return 0.;
        if (sticking_model == StickingProbabilityModel::ZhongTable) return bykov::sticking(n);
        return alpha_s == 0 ? Ps0 : Ps0 * exp(-alpha_s * er / removal(n + 1));
    }
    DSMC_HD double evap_rate(int n, double e) const {
        if (!evaporation || n <= three_body_max_size || e <= removal(n)) return 0.;
        // The kinetic barrier can change at melting, the actual debit cannot.
        double d = barrier(n, liquid(n, e));
        return nu0 * surface(n) * pow(fmax(0., 1 - d / e), .5 * zeta(n) - 1);
    }
};

// Temperature-independent VHS and total collision energy (TCE) factors.
// For b <= -3/2 the unshifted integral diverges. The legacy kernel
// automatically switches to a normalized low-energy cutoff there.
struct ClusterReactionRates {
    double vhs, psi;
    ClusterReactionRates() = default;
    explicit ClusterReactionRates(const MonatomicClusterParameters& m) {
        const double g = std::tgamma(2.5 - m.omega);
        vhs = pi * m.d_ref * m.d_ref * pow(4 * kBoltzmann * m.T_ref / m.m1, m.omega - .5) / g;
        psi = 0.;
        if (m.nucleation_kernel == NucleationKernel::Tce && m.kr_b > -1.5)
            psi = 2 * m.kr_a * g / (m.mean11(1.) * pow(kBoltzmann, m.kr_b + m.omega - 1) *
                                    std::tgamma(m.kr_b + 1.5));
    }
    DSMC_HD double rate11(const MonatomicClusterParameters& m, double cr2) const {
        return cr2 > 0 ? vhs * pow(cr2, 1 - m.omega) : 0.;
    }
    template<NucleationKernel kernel>
    DSMC_HD double probability(const MonatomicClusterParameters& m, double er, double density, double scale) const {
        if (!m.nucleation || m.max_size == 1) return 0;
        if constexpr (kernel == NucleationKernel::Tce) {
            if (er <= 0) return 0;
            if (m.kr_b > -1.5) return density * psi * pow(er, m.kr_b + m.omega - 1);
        }
        if constexpr (kernel == NucleationKernel::Regularized)
            return density * scale * pow(1 + er / (m.ereg_factor * m.D2()), m.kr_b + m.omega - 1);
        return er < m.Ecut_factor * m.D2() ? density * scale : 0.;
    }
    DSMC_HD double P_dim_raw(const MonatomicClusterParameters& m, double er, double density, double scale) const {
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
inline double diss_scale(const MonatomicClusterParameters& m, double t) {
    const double x = m.D2_K / t;
    constexpr int steps = 256;
    const double integral = math::simpsonQuadrature(0.0, 8.0, steps, [&](double u) {
        const double z = u * u;
        return 2.0 * u * exp(-z) * (x * x * (z / 2.0 + x / 6.0)) *
               pow(z / (x + z), m.diss_gamma);
    });
    const double volume = sqrt(2 * pi) * m.r_eq * m.r_eq / m.nu2 * sqrt(2 * kBoltzmann * t / m.m1);
    return m.kr(t) / (m.mean21(t) * volume * integral);
}

// Regularized lower incomplete gamma ratio P(a, x) from math::SpecialFunctions.
DSMC_HD inline double cutoff_rate(const MonatomicClusterParameters& m, double t) {
    const double a = 2.5 - m.omega;
    const double x = m.Ecut_factor * m.D2_K / t;
    const double fraction = math::regularizedLowerGamma(a, x);
    return 2 * m.kr(t) / (m.mean11(t) * fraction);
}
} // namespace dsmc::cluster
