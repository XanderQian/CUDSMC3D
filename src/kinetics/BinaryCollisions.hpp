// gas/collision.hpp — collision-model policy composition (template
// metaprogramming core).
//
// A collision model = ScatterLaw × InternalModel, assembled as
//   collision::Model<VSS, LarsenBorgnakke>
// The kernel dispatches every part with `if constexpr`, so a monatomic run
// (Model<VHS, Monoatomic>) carries zero internal-energy overhead.
//
// ScatterLaw contract:
//   dir(w, sp, rng) -> float3 : post-collision relative-velocity direction.
//     w = normalised incoming c_r; the law may ignore it (VHS) or bias
//     around it (VSS).
// InternalModel contract:
//   exchange(a, b, gas, rng, e_tr) : redistribute energy between the
//     translational pool e_tr (in/out) and the particles' internal modes.
#pragma once

#include <cmath>
#include "numerics/PrecisionTypes.hpp"
#include "kinetics/GasSpecies.hpp"
#include "particles/SimulationParticle.hpp"

namespace dsmc::collision {

/// Variable Hard Sphere: isotropic scattering in the CM frame.
struct VariableHardSphere {
    template <class Rng>
    static DSMC_HD float3 dir(float3 /*w*/, const SpeciesParameters&, Rng& rng) {
        const float c  = 2.f * rng.uniform() - 1.f;
        const float s  = sqrtf(fmaxf(0.f, 1.f - c * c));
        const float ph = 6.2831853f * rng.uniform();
        return make_float3(s * cosf(ph), s * sinf(ph), c);
    }
};

/// Variable Soft Sphere: cos(chi) = 2*r^{1/alpha}-1 around incoming c_r.
struct VariableSoftSphere {
    template <class Rng>
    static DSMC_HD float3 dir(float3 w, const SpeciesParameters& sp, Rng& rng) {
        const float chi = 2.f * powf(rng.uniform(),
                                     1.f / static_cast<float>(sp.alpha)) - 1.f;
        const float sx  = sqrtf(fmaxf(0.f, 1.f - chi * chi));
        const float ph  = 6.2831853f * rng.uniform();
        float3 t1 = fabsf(w.z) < 0.9f ? make_float3(w.y, -w.x, 0.f)
                                      : make_float3(0.f, -w.z, w.y);
        const float inv = 1.f / sqrtf(t1.x*t1.x + t1.y*t1.y + t1.z*t1.z + 1e-30f);
        t1.x *= inv; t1.y *= inv; t1.z *= inv;
        const float3 t2 = make_float3(w.y*t1.z - w.z*t1.y,
                                      w.z*t1.x - w.x*t1.z,
                                      w.x*t1.y - w.y*t1.x);
        const float cs = cosf(ph), sn = sinf(ph);
        return make_float3(chi*w.x + sx*(cs*t1.x + sn*t2.x),
                           chi*w.y + sx*(cs*t1.y + sn*t2.y),
                           chi*w.z + sx*(cs*t1.z + sn*t2.z));
    }
};

/// No internal modes — e_tr passes through untouched.
struct MonatomicExchange {
    template <unsigned N, class Rng>
    static DSMC_HD void exchange(SimulationParticle&, SimulationParticle&, const GasSpeciesTable<N>&,
                                 Rng&, float&, float) {}
};

/// Larsen-Borgnakke redistribution (continuous levels), serial form after
/// Bird / SPARTA collide_vss.cpp:
///
///   E_Dispose = e_tr                          (translational pool)
///   for each particle, for each mode {rot, vib}:
///       if mode unfrozen AND u < 1/Z_mode:    (per-particle acceptance)
///           E_Dispose += e_mode               (its old energy joins the pool)
///           e_mode'   = f * E_Dispose         (BL fraction)
///           E_Dispose -= e_mode'
///   e_tr' = E_Dispose                         (whatever is left)
///
/// For a mode with zeta_i = 2 the BL fraction is the closed form
///   f = 1 - u^{1/(2.5 - omega)}
/// where 2.5-omega = half the VSS translational dof of the collision pair —
/// the exponent belongs to the REMAINING pool, not the drawn mode.  For
/// zeta_i != 2 the general sampler is sample_bl(zeta_i/2 - 1, 1.5 - omega).
struct LarsenBorgnakke {
    /// General BL fraction sampler (rejection form, SPARTA sample_bl).
    template <class Rng>
    static DSMC_HD float sampleBorgnakkeLarsen(Rng& rng, float a, float b) {
        const float s = a + b;
        for (int k = 0; k < 64; ++k) {
            const float x = rng.uniform();
            const float y = powf(x * s / a, a) * powf((1.f - x) * s / b, b);
            if (rng.uniform() < y) return x;
        }
        return a / s;                            // mean fallback
    }

    /// BL energy fraction for a mode of dof zeta drawn from E_Dispose.
    template <class Rng>
    static DSMC_HD float fraction(float zeta, float omega, Rng& rng) {
        if (zeta == 2.f)
            return 1.f - powf(rng.uniform(), 1.f / (2.5f - omega));
        return sampleBorgnakkeLarsen(rng, 0.5f * zeta - 1.f, 1.5f - omega);
    }

    /// omega_pair = VSS omega of the collision pair (spp.omega).
    template <unsigned N, class Rng>
    static DSMC_HD void exchange(SimulationParticle& a, SimulationParticle& b,
                                 const GasSpeciesTable<N>& gas,
                                 Rng& rng, float& e_tr, float omega_pair) {
        float E = e_tr;
        SimulationParticle* ps[2] = {&a, &b};
        for (SimulationParticle* p : ps) {
            const SpeciesParameters& sp = gas.sp[p->species];
            const float zr = static_cast<float>(sp.z_rot);
            if (sp.zeta_rot > 0.0 && zr > 0.f &&
                rng.uniform() < 1.f / zr) {
                E += p->e_rot;
                p->e_rot = fraction(static_cast<float>(sp.zeta_rot),
                                    omega_pair, rng) * E;
                E -= p->e_rot;
            }
            const float zv = static_cast<float>(sp.z_vib);
            if (sp.zeta_vib > 0.0 && zv > 0.f &&
                rng.uniform() < 1.f / zv) {
                E += p->e_vib;
                p->e_vib = fraction(static_cast<float>(sp.zeta_vib),
                                    omega_pair, rng) * E;
                E -= p->e_vib;
            }
        }
        e_tr = fmaxf(E, 0.f);
    }
};

/// Composed model handed to GasDynamicsGpuSolver / DsmcSimulation as a single type.
template <class ScatterLaw_, class InternalModel_>
struct CollisionPhysics {
    using Scattering = ScatterLaw_;
    using Internal   = InternalModel_;
};

// Canonical instantiations
using VhsMonatomic = CollisionPhysics<VariableHardSphere, MonatomicExchange>;
using VhsLb   = CollisionPhysics<VariableHardSphere, LarsenBorgnakke>;
using VssLb   = CollisionPhysics<VariableSoftSphere, LarsenBorgnakke>;

} // namespace dsmc::collision
