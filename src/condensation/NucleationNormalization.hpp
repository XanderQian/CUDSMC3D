// VHS average of (1 + E/E_reg)^chi. Integrate once at startup, keeping
// the temperature dependence inside the quadrature to FP64 precision.
#pragma once
#include "condensation/ClusterThermodynamics.hpp"
#include <algorithm>

namespace dsmc::cluster {
struct RegularizedNucleationTable {
    // Same temperature span as the dissociation table, 8 panels/octave.
    static constexpr int panels = 8, terms = 16, first = -12, last = 20;
    double coeff[(last - first) * panels][terms];

    // z=E/kT, s=log(z) removes the endpoint singularity. The trapezoidal
    // rule in s resolves both the Gamma tail and the E_reg transition.
    // At each node expand (1 + z T / T_reg)^chi about the panel centre:
    // (1+q)^chi * (1 + d q/(1+q))^chi, q=z T0/T_reg, d=(T-T0)/T0.
    // |d| <= 1/17, so terms of order 16 and up are below roundoff for Ar.
    explicit RegularizedNucleationTable(const MonatomicClusterParameters& m) {
        const long double a = 2.5L - m.omega, chi = m.kr_b + m.omega - 1;
        const long double treg = m.ereg_factor * m.D2_K;
        constexpr long double h = .125L;
        const long double scale = h / std::tgamma(a);
        for (int i = 0; i < (last - first) * panels; ++i) {
            const long double t0 = std::ldexp(1.L + (i % panels + .5L) / panels, first + i / panels);
            long double moment[terms]{};
            const int lo = int((std::min(0.L, std::log(treg / t0)) - 32) / h);
            for (int j = lo; j <= 4 / h; ++j) {
                const long double s = j * h, z = std::exp(s), q = z * t0 / treg;
                long double w = std::exp(a * s - z + chi * std::log1p(q));
                for (auto& v : moment) {
                    v += w;
                    w *= q / (1 + q);
                }
            }
            long double factor = scale;
            for (int k = 0; k < terms; ++k) {
                coeff[i][k] = double(factor * moment[k]);
                factor *= (chi - k) / (k + 1);
            }
        }
    }

    DSMC_HD double mean(double t) const {
        int e;
        // The upper end is exclusive, so the last mantissa stays in panel 7.
        const double t_max = nextafter(ldexp(1., last), 0.);
        const double x = 2 * frexp(fmin(t_max, fmax(ldexp(1., first), t)), &e);
        const int j = int((x - 1) * panels);
        const double centre = 1 + (j + .5) / panels;
        const double d = (x - centre) / centre;
        const double* c = coeff[(e - 1 - first) * panels + j];
        double v = c[terms - 1];
        for (int k = terms - 2; k >= 0; --k) v = c[k] + d * v;
        return v;
    }
    DSMC_HD double rate(const MonatomicClusterParameters& m, double t) const {
        return 2 * m.kr(t) / (m.mean11(t) * mean(t));
    }
};
} // namespace dsmc::cluster
