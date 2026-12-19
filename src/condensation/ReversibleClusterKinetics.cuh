// condensation/ReversibleClusterKinetics.cuh — mixture and small-cluster
// kinetic operators. All energies are joules except dimensionless variables
// inside the reverse triplet flux integral.
#pragma once

#include "condensation/ClusterThermodynamics.hpp"
#include "math/RandomNumberGenerator.hpp"
#include "math/SpecialFunctions.hpp"
#include "particles/SimulationParticle.hpp"

namespace dsmc::cluster {

struct MixtureReactionChemistry {
    ClusterPhysicsModel m;
    SpeciesParameters sp[maxSpeciesCount];
    double vhs[maxSpeciesCount][maxSpeciesCount];

    MixtureReactionChemistry(const ClusterPhysicsModel& model, const GasMixture& gas) : m(model), vhs{} {
        for (int i = 0; i < gas.n; ++i)
            sp[i] = gas.sp[i];
        auto& a = sp[m.condensable_species];
        a.mass = m.m1;
        a.d_ref = m.d_ref;
        a.t_ref = m.T_ref;
        a.omega = m.omega;
        a.zeta_rot = a.zeta_vib = 0;
        for (int i = 0; i < gas.n; ++i)
            for (int j = 0; j < gas.n; ++j) {
                auto p = pairParameters(sp[i], sp[j]);
                vhs[i][j] = p.referenceCrossSection() * pow(4 * kBoltzmann * p.t_ref / p.mass, p.omega - .5) /
                            std::tgamma(2.5 - p.omega);
            }
    }
    DSMC_HD double rate(int i, int j, double cr2) const {
        return cr2 > 0 ? vhs[i][j] * pow(cr2, 1 - .5 * (sp[i].omega + sp[j].omega)) : 0.;
    }
};

// ceint is authoritative even for a two-mode carrier. Recover the second
// mode as a residual so rounding the float mirror never leaks energy.
struct InternalEnergyModes {
    double rot, vib;
    __device__ InternalEnergyModes(const SpeciesParameters& sp, const SimulationParticle& p, double total) {
        rot = sp.zeta_vib ? fmin(total, double(p.e_rot)) : total;
        vib = total - rot;
    }
    __device__ void store(SimulationParticle& p, double& total) const {
        p.e_rot = float(rot);
        p.e_vib = float(vib);
        total = rot + vib;
    }
    // Serial LB. A stabilizing spectator exchanges with the unweighted
    // pair-CM relative mode (shape 3/2), a VHS partner with 5/2-omega.
    __device__ void exchange(math::Pcg32Generator& r, const SpeciesParameters& sp, double& tr, double shape,
                             bool spectator = false) {
        auto draw = [&](double dof, double z, double& e) {
            if (dof <= 0 || !(spectator || (z > 0 && r.bernoulli(1 / z)))) return;
            double pool = tr + e;
            e = r.sampleBeta(.5 * dof, shape) * pool;
            tr = pool - e;
        };
        draw(sp.zeta_rot, sp.z_rot, rot);
        draw(sp.zeta_vib, sp.z_vib, vib);
    }
};

// Use the smaller mass fraction in both transforms. Independently rounding
// a/(a+b) and b/(a+b) can make their sum systematically less than one.
__device__ inline Velocity centerOfMass(Velocity va, double a, Velocity vb, double b) {
    if (a == b) return (va + vb) * .5;
    if (a > b) return va + (vb - va) * (b / (a + b));
    return vb + (va - vb) * (a / (a + b));
}

struct TwoBodyRecoil {
    Velocity first, second;
    __device__ TwoBodyRecoil(math::Pcg32Generator& r, Velocity cm, double a, double b, double tr) {
        // Invert the same reduced mass used to calculate incoming energy.
        const double mu = a * b / (a + b);
        Velocity rel = r.sampleUnitDirection() * sqrt(tr / (.5 * mu));
        if (a == b) {
            first = cm + rel * .5;
            second = cm - rel * .5;
        } else if (a > b) {
            first = cm + rel * (b / (a + b));
            second = first - rel;
        } else {
            second = cm - rel * (a / (a + b));
            first = second + rel;
        }
    }
};

__device__ inline double sampleThermalModes(SimulationParticle& p, const SpeciesParameters& sp,
                                            math::Pcg32Generator& rng, double t) {
    double er = sp.zeta_rot ? rng.sampleGamma(.5 * sp.zeta_rot) * kBoltzmann * t : 0.;
    double ev = sp.zeta_vib ? rng.sampleGamma(.5 * sp.zeta_vib) * kBoltzmann * t : 0.;
    p.e_rot = float(er);
    p.e_vib = float(ev);
    return er + ev;
}

__device__ inline double sampleWallInternalEnergy(math::Pcg32Generator& rng, int n, double e,
                                                  double t, double alpha) {
    if (n < 2 || alpha <= 0 || (alpha < 1 && rng.uniform() >= alpha)) return e;
    return rng.sampleGamma(.5 * zeta(n)) * kBoltzmann * t;
}

struct TripletSplitEnergies {
    double parent, pair, spectator;
};

__device__ inline double reverse_rate(const ClusterPhysicsModel& m, int g, double t, double tr, double e,
                                      double formation, math::Pcg32Generator& r, TripletSplitEnergies& out) {
    const double d = m.removal(g), excess = tr + e - d;
    if (excess <= 0) return 0;
    const double kt = kBoltzmann * t, x = d / kt, z = excess / kt;
    const bool tce = m.nucleation_kernel == NucleationKernel::Tce && m.kr_b > -1.5;
    const double a = tce ? 1.5 + m.kr_b : 2.5 - m.omega;
    const double h = .5 * zeta(g), b = .5 * zeta(g - 1), s = a + 1.5;
    double log_weight = 0;
    out.parent = 0;
    if (g > 2) {
        const double limit = m.removal(g - 1), y = limit / kt;
        // Integrate the previous internal energy over [0,min(z,y)].
        // In the cold limit use the unrestricted beta proposal to avoid
        // importance weights growing as a high power of the parent size.
        if (y >= z) {
            out.parent = excess * r.sampleBeta(b, s);
            log_weight = lgamma(b + 1) + b * log(z / y) - math::logBoundPartition(b, y) +
                         (s - 1) * log(z) - lgamma(b + s);
        } else {
            out.parent = limit * pow(r.uniformOpen(), 1 / b);
            log_weight = -math::logBoundPartition(b, y) +
                         (s - 1) * log((excess - out.parent) / kt) - lgamma(s);
        }
    } else {
        log_weight = (s - 1) * log(z) - lgamma(s);
    }
    const double left = excess - out.parent;
    out.pair = left * r.sampleBeta(a, 1.5);
    out.spectator = left - out.pair;
    const double forward = m.kr(t);
    if (!tce) {
        // w.formation includes the inverse collision average of this
        // profile. Use the same normalization for the outgoing pair.
        if (m.nucleation_kernel == NucleationKernel::Regularized)
            log_weight += (m.kr_b + m.omega - 1) * log1p(out.pair / (m.ereg_factor * m.D2()));
        else if (out.pair >= m.Ecut_factor * m.D2())
            return 0;
        log_weight += log(formation * m.mean11(t) / (2 * forward));
    }
    // g_rel / <g_rel> = sqrt(pi*tr/(4*kT)) for ANY reduced mass.
    // The carrier cross section and mass thus cannot shift equilibrium.
    double log_k = m.log_kc(g, t, m.liquid(g, e)) + x;
    return forward * m.kappa(g) * sqrt(.25 * pi * tr / kt) *
           exp(log_weight + log_k + math::logBoundPartition(h, x)) / (z + x / (h + 1));
}

} // namespace dsmc::cluster
