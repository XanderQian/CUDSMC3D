// io/config.hpp — run configuration (host, C++23).
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>
#include "numerics/PrecisionTypes.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "axisymmetry/AxisymmetricGeometry.hpp"
#include "kinetics/GasSpecies.hpp"
#include "condensation/ClusterThermodynamics.hpp"
#include "condensation/SizeDistributionStation.hpp"
#include "geometry/ImmersedBody.hpp"
#include "geometry/TriangulatedSurface.hpp"
#include "geometry/ThermalConductionMesh.hpp"
#include "mesh/AdaptiveOctree.hpp"

namespace dsmc {

struct SimulationConfig {
    bool axisymmetric = false, radial_weight = false;
    axis::AxisymmetricOptions axis{};
    bool collision_subcells = false; // refine dense monatomic rings for NTC
    // --- domain ------------------------------------------------------
    math::Vector<Real,3> lo{};                        ///< global domain origin
    math::Vector<Real,3> hi{};                        ///< global domain upper bound
    std::array<Index,3> cells{32,32,32};     ///< global cells per axis
    std::array<BoundaryKind,6> bc_kind{};          ///< face kinds, 2*axis+side
    std::array<FaceBoundaryParameters,6> bc{};

    // --- immersed surfaces ---------------------------------------------
    SurfTable surf{};                        ///< level-set bodies (analytic+STL)
    std::vector<surf::TriangulatedSurface> stl{};        ///< host meshes for Stl bodies
    /// body-fitted conduction meshes (surfaces: cond_mesh); index via
    /// AnalyticBody::cond (-1 = isothermal scalar-T body)
    std::vector<surf::ThermalConductionMesh> cond{};
    /// DSMC steps between implicit conduction solves (multirate window);
    /// 0 -> solve once per `steps` (a single quasi-static update)
    int cond_every = 0;
    /// nodal-field CSV dump cadence [steps] (rank 0, body-local coords)
    int cond_out_every = 0;

    // --- gas ----------------------------------------------------------
    cluster::ClusterPhysicsModel cluster{};              ///< one condensable species and optional carriers
    std::vector<cluster::SizeDistributionStation> csd_stations;
    GasMixture gas{};                      ///< species table + fractions
    /// real molecules per sim particle; <= 0 -> derived as n0*V_cell/ppc
    Real  fn        = 0.0;
    Real  t0        = 300.0;    ///< initial temperature [K]
    Real  n0        = 1e20;     ///< initial number density [1/m^3]
    math::Vector<VReal,3> v0{};          ///< initial drift
    std::string ic    = "uniform";  ///< uniform | tgv | vacuum or reservoir (axisymmetric)
    Real  ic_u0     = 0.0;      ///< TGV velocity amplitude [m/s]

    // --- numerics -----------------------------------------------------
    int    ppc        = 20;         ///< sim particles per cell at init
    Real   dt         = 1e-7;       ///< timestep [s]
    int    steps      = 1000;
    int    sample_every   = 10;
    int    diag_every     = 100;
    int    output_every   = 500;
    Index  max_particles  = 0;          ///< 0 = fill the 80%-VRAM arena
    std::uint64_t seed    = 12345;
    std::string  collision_model = "vss";   ///< vss | vhs
    std::string  exchange        = "auto";  ///< auto | nccl | mpi
    std::string  output_prefix   = "output/field";

    /// Point-particle two-phase coupling (SPARTA fix point/particle port).
    /// `on` is set by the presence of a `point_particles:` block.
    struct PointParticleSettings {
        bool        on        = false;
        std::string file;              ///< particle list file
        int         every     = 1;     ///< coupling cadence [steps]
        bool        feedback  = true;  ///< two-way momentum/energy dump
        int         drag      = 1;     ///< 1 = Singh analytic, 0 = Cd table
        std::string drag_table;
        bool        temperature = false; ///< evolve particle T via Q_conv
        int         heat      = 1;     ///< 1 = GSS analytic, 0 = St table
        std::string heat_table;
        bool        dem       = false; ///< DEM soft-sphere contacts
        double      kn        = 0.0;   ///< normal stiffness [N/m]
        double      kt        = 0.0;   ///< tangential stiffness [N/m]
        double      gn        = 0.0;   ///< normal damping [kg/s]
        double      gt        = 0.0;   ///< tangential damping [kg/s]
        double      mu        = 0.0;   ///< Coulomb friction coeff
        double      fnum_s    = 1.0;   ///< real grains per point particle
        double      gravity[3]{};
        int         smooth    = 1;     ///< EMA smoothing window
        double      sigma     = 1.0;   ///< thermal accommodation
        bool        surf      = true;  ///< specular bounce off bodies
        double      surf_e    = 1.0;   ///< restitution for surf bounces
        Index       max_pp    = 65536; ///< staging capacity per rank
        std::string traj;              ///< CSV trajectory dump path
        int         traj_every = 0;    ///< dump cadence [steps], 0 = off
        std::string h5_prefix;         ///< HDF5+XDMF dump prefix (empty=off)
        int         h5_every  = 0;     ///< HDF5 dump cadence [steps], 0=off
    } pp{};

    /// Isothermal bath for driven/forced runs: every `every` steps the
    /// peculiar velocities (relative to each cell's bulk velocity) are
    /// rescaled by one global factor so the domain-mean translational
    /// temperature relaxes to T0.  The coherent field is untouched —
    /// per-cell momentum and bulk kinetic energy are preserved exactly
    /// (v' = u + lam*(v-u)).  Global, not per-cell: a per-cell pin
    /// would also erase the real temperature fluctuations the run is
    /// meant to resolve.
    struct ThermostatSettings {
        bool  on    = false;
        int   type  = 0;     ///< 0 = rescale (isokinetic), 1 = berendsen
        Real  T0    = -1;    ///< target [K]; <=0 -> gas.t0
        Real  tau   = 0;     ///< berendsen relaxation time [s]
        int   every = 10;    ///< application cadence [steps]
    } th{};

    /// Physical-space mode-sum velocity forcing for statistically
    /// stationary homogeneous turbulence (see fc/forcing.hpp):
    /// F(x) = sum e_i cos(k_i.x + phi_i), v_p += A*dt*F — commensurate
    /// integer wave vectors in a low-k shell, Helmholtz-split
    /// polarisation set at synthesis (chi = dilatational fraction),
    /// OU-diffused phases, constant-energetics amplitude injecting
    /// exactly eps per unit mass per step.
    struct ForcingSettings {
        bool   on     = false;
        int    nmodes = 64;    ///< cap on modes drawn from the band
        double kmin   = 1.0;   ///< |k| band, multiples of 2*pi/L_min
        double kmax   = 2.0;
        double chi    = 0.0;   ///< dilatational fraction [0,1]
        double eps    = 0.0;   ///< injection per unit mass [m^2/s^3]
        double tau    = 0.0;   ///< phase correlation time [s], 0=static
        double amax   = 0.0;   ///< optional |A| cap [m/s^2], 0 = off
        int    every  = 1;     ///< kick cadence [steps]
        std::uint64_t seed = 0;///< wave-table seed (0 -> run.seed)
        // Tripping schedule: kick only for step in [t0,t1) with linear
        // `ramp`-step edges on both ends (t1 < 0 -> open-ended, ramp 0
        // -> sharp switch).  Outside the window force_step() is a no-op
        // and the amplitude resets — the turbulence must self-sustain.
        long   t0     = 0;     ///< window start step
        long   t1     = -1;    ///< window end step (-1 = open-ended)
        long   ramp   = 0;     ///< ramp-in/out length [steps]
        // Streak-mode tripping (Schoppa & Hussain style): append one
        // deterministic mode k=(0,0,stripes*2pi/Lz), e=(1,0,0) — a
        // spanwise-alternating streamwise force, div-free by
        // construction, that manufactures high/low-speed streaks
        // directly.  stripes = number of stripe periods across Lz.
        int    stripes= 0;     ///< streak mode spanwise wavenumber (0=off)
    } fc{};

    /// Uniform constant body force on the gas (pressure-gradient drive
    /// for force-driven channel flow etc.): v_p += g*dt_eff applied
    /// every `every` steps to every live particle.  Net-momentum
    /// injection is intentional — it is balanced by wall friction,
    /// not by an energetics controller (unlike `forcing:`).
    struct BodyForceSettings {
        bool   on     = false;
        double g[3]   = {0, 0, 0};   ///< acceleration [m/s^2]
        int    every  = 1;           ///< kick cadence [steps]
    } bf{};

    /// GPU-native 2-D quadtree / 3-D octree adaptive mesh refinement (AMR).
    struct AdaptiveMeshSettings {
        bool   on         = false;
        int    max_level  = 2;     ///< max refinement depth (1 .. kMaxAmrLevel)
        Index  max_cells  = 0;     ///< Arena leaf capacity (0 -> 8 * n_root)
        int    every      = 0;     ///< dynamic adaptation cadence [steps] (0=static)
        int    surf_level = 0;     ///< target level near immersed bodies
        double surf_band  = 1.5;   ///< surface distance band [root dx units]
        double kn_split   = 0.0;   ///< refine when dx / lambda_mfp > kn_split
        double kn_merge   = 0.0;   ///< coarsen when dx / lambda_mfp < kn_merge
        int    min_ppc    = 8;     ///< min particles/cell required after split
        int    n_boxes    = 0;
        std::array<RefinementRegion, kMaxAmrBoxes> boxes{};
    } amr{};

    /// Dynamic MPI load balancing via non-uniform Cartesian product cuts
    /// (see parallel/balance.hpp).  Every `every` steps the per-axis cell
    /// boundaries are re-partitioned by a particle-count+leaf weight field;
    /// the product topology is preserved so each face keeps exactly one
    /// neighbour and the whole migration machinery is reused as-is.
    /// Repartition resets the sampling accumulators (sigcrmax re-adapts
    /// within a few collide steps, bounded by the 4N cap) and re-seeds AMR
    /// refinement from the root grid.
    struct LoadBalanceSettings {
        bool   on      = false;
        int    every   = 0;     ///< repartition cadence [steps]
        double thresh  = 1.25;  ///< trigger only when w_max/w_mean > thresh
        double grow    = 1.5;   ///< per-axis block growth cap (buffer sizing)
        double leaf_w  = 4.0;   ///< per-cell overhead weight [particle units]
    } bal{};

    static std::expected<SimulationConfig, std::string> load(const std::string& path);
};

/// Flux of molecules into the domain through a Maxwellian inlet (per area·s):
///   Phi = n * ( sigma/sqrt(2pi)*exp(-s^2/2) + u_n/2*(1+erf(s/sqrt(2))) )
/// with s = u_n/sigma and u_n the inward normal drift.
Real inlet_flux(Real n, Real T, Real m, Real u_n);

} // namespace dsmc
