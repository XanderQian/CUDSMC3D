// pp/pp_types.hpp — point-particle coupling PODs shared between host
// orchestration code and device kernels (port of SPARTA fix
// point/particle, Shin et al. 2024 mean-field two-phase coupling).
// Must stay C++20-clean and trivially copyable — included from .cu.
#pragma once

#include "core/types.hpp"

namespace dsmc::pp {

/// One point particle — a mathematical point representing `fnum_s` real
/// solid grains.  Gas does NOT collide with it; it feels drag/heat
/// correlations from its cell's sampled gas state, and the reaction
/// momentum/energy is fed back into that cell's gas (mean field).
struct PointParticle {
    int    id = 0, type = 0;
    int    icell = -1;            ///< local cell index (owned), -1 = unknown
    int    active = 1;
    double x[3]{};
    double v[3]{};
    double omega[3]{};
    double demf[3]{};             ///< DEM contact force [N]
    double demtorque[3]{};        ///< DEM contact torque [N m]
    double radius  = 0.0;         ///< [m]
    double mass    = 0.0;         ///< real kg of ONE grain
    double moment  = 0.0;         ///< moment of inertia [kg m^2]
    double temp    = 0.0;         ///< grain temperature [K]
    double rho_mat = 0.0;         ///< material density [kg/m^3]
    double cp      = 0.0;         ///< specific heat [J/(kg K)]
};

/// Per-cell sampled gas state (real units), written by k_pp_cellstate,
/// read by k_pp_feedback and gathered to host for the force path.
struct CellState {
    double n = 0;                 ///< live sim-particle count
    double rho = 0;               ///< mass density [kg/m^3]
    double mmean = 0;             ///< mean molecular mass [kg]
    double temp = 0;              ///< translational T, peculiar v [K]
    double u[3]{};                ///< mass-weighted bulk velocity [m/s]
    double etr = 0;               ///< real translational thermal energy [J]
    double erot = 0;              ///< real rotational energy [J]
    double real_mass = 0;         ///< real gas mass in cell [kg]
    double frac_th = 0, frac_rot = 0;   ///< equipartition splits
    // transport properties (VSS, Wilke mixture rules):
    double mu = 0, kappa = 0, lambda = 0, gamma_mix = 0, rsp = 0, cpmix = 0,
           prandtl = 0, wmix = 0;
    double nrho[8]{};             ///< per-species number density [1/m^3]
};

/// Feedback ledger entry — one per touched cell (host merges duplicate
/// cells before upload).  `f` is the force ON THE GAS [N] acting over
/// dt_eff; `dke`/`dint` are real J INTO the solid phase.
struct Deposit {
    int    cell = -1;
    double f[3]{};
    double dke = 0, dint = 0;
};

} // namespace dsmc::pp
