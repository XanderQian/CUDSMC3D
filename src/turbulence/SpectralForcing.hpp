// forcing.hpp — physical-space mode-sum velocity forcing for
// statistically stationary homogeneous isotropic turbulence (host, C++20).
//
// The momentum source is a superposition of plane waves evaluated at each
// particle's position:
//
//     F(x,t) = sum_i  e_i * cos(k_i . x + phi_i(t))
//     v_p   += A * dt * F(x_p)
//
// Physics decisions are all made at wave-table synthesis time:
//   * wave vectors are commensurate with the box, k = 2 pi (n_d / L_d),
//     so F is periodic and injects ~zero net momentum;
//   * |k| is restricted to a narrow low-wavenumber shell — energy enters
//     at large scales and cascades down;
//   * each mode's polarisation e_i is chosen from the Helmholtz split:
//     e . k = 0 (solenoidal, stirring) with probability 1 - chi, or
//     e || k (dilatational/compressive) with probability chi — the exact
//     fraction the spectral codes project to enforce every step;
//   * phases phi_i diffuse as a Wiener process with correlation time
//     `tau`, so the turbulence cannot imprint on a frozen force field.
//
// The per-step amplitude A solves the constant-energetics quadratic
//   A*dt*Q + 0.5*(A*dt)^2*R = eps*M*dt,
//   Q = sum m v.F,  R = sum m F^2,  M = sum m      (sim-particle sums,
// fn cancels) so every kick injects exactly eps*M*dt of kinetic energy.
// The positive root stays finite even at cold start (Q ~ 0) — this is
// the Bassenne et al. (2016) constant-energetics construction, which is
// why we use it instead of rescaling A = eps/<u.F> directly.
//
// Unlike linear forcing f = A*u, the mode field does not amplify the
// cell sampling noise: F(x) is smooth and identical for every particle
// at a point, so <c.F> = 0 in expectation and the kick touches the
// peculiar velocities only at O(grad F * dx * dt).

#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "numerics/PrecisionTypes.hpp"
#include "mesh/CartesianBlock.hpp"

namespace dsmc::fc {

/// One plane-wave mode.  POD shared with the device kick kernel.
struct Mode {
    float k[3];   ///< commensurate wave vector [rad/m]
    float e[3];   ///< unit polarisation: e.k=0 solenoidal / e||k dilat.
    float phi;    ///< phase [rad], Wiener-diffused by ou_advance
};

/// Solve dK = A*dt*Q + 0.5*A^2*dt^2*R = eps*M*dt for A (smallest
/// positive root).  Always finite for R > 0; 0 for degenerate inputs.
inline double solve_A(double Q, double R, double M, double eps,
                      double dt_eff) {
    if (R <= 0 || M <= 0 || eps <= 0 || dt_eff <= 0) return 0.0;
    const double disc = Q * Q + 2.0 * R * dt_eff * eps * M;
    return (-Q + std::sqrt(disc)) / (R * dt_eff);
}

/// Enumerate commensurate wave vectors in the shell kmin..kmax
/// (multiples of 2 pi / L_min) and assign polarisation + phase.
/// Deterministic given `seed` — call on every rank with the same seed
/// so the force field is domain-global.  Uses the GLOBAL bounds:
/// the local partition (esp. a load-balanced non-uniform cut) must
/// never change the wave table.
inline std::vector<Mode> build_modes(const CartesianBlock& g, double kmin,
                                     double kmax, double chi,
                                     int nmodes, std::uint64_t seed,
                                     int stripes = 0) {
    const double L[3] = {g.ghi[0] - g.glo[0], g.ghi[1] - g.glo[1],
                         g.ghi[2] - g.glo[2]};
    const double Lref = std::min({L[0], L[1], L[2]});
    const double klo = kmin * 2.0 * M_PI / Lref;
    const double khi = kmax * 2.0 * M_PI / Lref;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> uphi(0.0, 2.0 * M_PI);
    std::normal_distribution<double> nrm(0.0, 1.0);

    int nmax[3];
    for (int d = 0; d < 3; ++d)
        nmax[d] = static_cast<int>(std::ceil(khi * L[d] / (2.0 * M_PI)));

    std::vector<Mode> cand;
    for (int nx = -nmax[0]; nx <= nmax[0]; ++nx)
        for (int ny = -nmax[1]; ny <= nmax[1]; ++ny)
            for (int nz = -nmax[2]; nz <= nmax[2]; ++nz) {
                if (!nx && !ny && !nz) continue;
                Mode m{};
                m.k[0] = static_cast<float>(2.0 * M_PI * nx / L[0]);
                m.k[1] = static_cast<float>(2.0 * M_PI * ny / L[1]);
                m.k[2] = static_cast<float>(2.0 * M_PI * nz / L[2]);
                const double km = std::sqrt(
                    static_cast<double>(m.k[0]) * m.k[0] +
                    static_cast<double>(m.k[1]) * m.k[1] +
                    static_cast<double>(m.k[2]) * m.k[2]);
                if (km < klo || km > khi) continue;
                cand.push_back(m);
            }
    if (cand.empty()) return cand;
    std::shuffle(cand.begin(), cand.end(), rng);
    if (nmodes > 0 && cand.size() > static_cast<std::size_t>(nmodes))
        cand.resize(static_cast<std::size_t>(nmodes));

    for (auto& m : cand) {
        const double km = std::sqrt(
            static_cast<double>(m.k[0]) * m.k[0] +
            static_cast<double>(m.k[1]) * m.k[1] +
            static_cast<double>(m.k[2]) * m.k[2]);
        const double kh[3] = {m.k[0] / km, m.k[1] / km, m.k[2] / km};
        if (u01(rng) < chi) {
            for (int d = 0; d < 3; ++d)
                m.e[d] = static_cast<float>(kh[d]);
        } else {
            // project a random vector onto the plane perp k, redraw if
            // it lands nearly parallel to k
            double e[3], en = 0;
            do {
                const double r[3] = {nrm(rng), nrm(rng), nrm(rng)};
                const double rk = r[0]*kh[0] + r[1]*kh[1] + r[2]*kh[2];
                for (int d = 0; d < 3; ++d) e[d] = r[d] - rk * kh[d];
                en = std::sqrt(e[0]*e[0] + e[1]*e[1] + e[2]*e[2]);
            } while (en < 0.1);
            for (int d = 0; d < 3; ++d)
                m.e[d] = static_cast<float>(e[d] / en);
        }
        m.phi = static_cast<float>(uphi(rng));
    }
    // deterministic streak mode appended LAST so the nmodes cap and the
    // polarisation loop never drop or overwrite it
    if (stripes > 0) {
        Mode s{};
        s.k[2] = static_cast<float>(stripes * 2.0 * M_PI / L[2]);
        s.e[0] = 1.0f;
        s.phi  = 0.0f;
        cand.push_back(s);
    }
    return cand;
}

/// Tripping envelope: 0 outside [t0, t1), linear `ramp`-step edges at
/// both ends, 1 inside.  t1 < 0 = open-ended; ramp <= 0 = sharp
/// on/off.  Pure function of the step index — identical on every rank.
inline double envelope(long t, long t0, long t1, long ramp) {
    if (t < t0 || (t1 >= 0 && t >= t1)) return 0.0;
    double s = 1.0;
    if (ramp > 0) {
        s = std::min(s, (t - t0 + 1.0) / static_cast<double>(ramp));
        if (t1 >= 0)
            s = std::min(s, static_cast<double>(t1 - t) /
                            static_cast<double>(ramp));
        s = std::clamp(s, 0.0, 1.0);
    }
    return s;
}

/// Wiener diffusion of phases.  The mode correlation then decays as
/// <e^{i(phi(t)-phi(0))}> = exp(-sigma^2 t / 2); sigma^2 = 2/tau gives
/// a field correlation time of `tau` (~ one eddy turnover).
/// tau <= 0 keeps the field static.
inline void ou_advance(std::vector<Mode>& modes, double dt, double tau,
                       std::mt19937_64& rng) {
    if (tau <= 0) return;
    std::normal_distribution<double> nrm(0.0,
                                         std::sqrt(2.0 * dt / tau));
    for (auto& m : modes) m.phi += static_cast<float>(nrm(rng));
}

} // namespace dsmc::fc
