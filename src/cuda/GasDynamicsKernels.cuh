// device/device_ops.cuh — host-callable device operation table.
//
// Definitions live in device/kernels.cu with explicit instantiation over the
// collision model; .cu is the only TU that includes CUDA device headers.
//
// Ping-pong convention: the particle array alternates between two buffers
// `cur` and `alt`.  compact() and sort_by_cell() write into `alt` and the
// CALLER swaps the pointers — a full D2D copy-back is never needed.
//
// Temp storage: all cub algorithms draw from a fixed scratch (sc.cub_temp)
// whose size is queried once at start-up via cub_temp_bytes().
#pragma once

#include <cuda_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include "numerics/PrecisionTypes.hpp"
#include "kinetics/GasSpecies.hpp"
#include "mesh/CartesianBlock.hpp"
#include "mesh/AdaptiveOctree.hpp"
#include "particles/SimulationParticle.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "geometry/ImmersedBody.hpp"
#include "multiphase/PointParticleState.hpp"
#include "turbulence/SpectralForcing.hpp"
#include "numerics/SolverConcepts.hpp"
#include "condensation/ClusterDeviceState.cuh"

namespace dsmc {

/// Scratch buffers shared by several kernels — allocated once from the
/// arena, sized for the full particle capacity.
struct SimulationDeviceBuffers {
    Index*     cell_id    = nullptr;   ///< [cap]      cell per particle
    Index*     cell_id_s  = nullptr;   ///< [cap]      radix-sorted keys
    Index*     perm       = nullptr;   ///< [cap]      sequence / sort input
    Index*     perm_s     = nullptr;   ///< [cap]      radix-sorted permutation
    Index*     cell_off   = nullptr;   ///< [n_cells+1] CSR ranges into sorted p
    Index*     cell_cnt   = nullptr;   ///< [n_cells]   histogram scratch
    Index*     send_idx   = nullptr;   ///< [6*cap] per-face migrant lists
    Index*     send_cnt   = nullptr;   ///< [6] migrant counters (+ d_count)
    SimulationParticle*  sbuf_lo    = nullptr;   ///< [cap] send payload, lo face
    SimulationParticle*  sbuf_hi    = nullptr;   ///< [cap] send payload, hi face
    Index*     emit_cnt   = nullptr;   ///< [6] per-face emit counts (device)
    Index*     emit_off   = nullptr;   ///< [6] per-face emit offsets (device)
    CellSamplingAccumulator* accum      = nullptr;   ///< [n_cells] sampling accumulators
    double*    d_diag     = nullptr;   ///< [7] diagnostic reduction target
    double*    body_ft    = nullptr;   ///< [6*MaxB] per-body {force,torque}
                                       ///< impulse accumulators (Ns, N m s)
    float*     flow_frac  = nullptr;   ///< [n_cells] cut-cell flow fraction
    // --- point-particle coupling (allocated only when pp is enabled) ---
    pp::GasCellMoments*     pp_cell     = nullptr; ///< [n_cells] sampled gas state
    pp::GasCellMoments*     pp_ema      = nullptr; ///< [n_cells] device EMA gas state
    pp::GasCellMoments*     pp_gather   = nullptr; ///< [ppcap] gather staging
    Index*             pp_idx      = nullptr; ///< [ppcap] cell indices to gather
    pp::InterphaseDeposit*       pp_dep      = nullptr; ///< [ppcap] feedback ledger upload
    pp::PointParticle* pp_pts      = nullptr; ///< [ppcap] device-resident grains
    double*            pp_cell_buf = nullptr; ///< [5*n_cells] per-cell {fx,fy,fz,dke,dint}
    double*            pp_diag     = nullptr; ///< [4] {cum_imp[3], cum_heat} on device
    // --- isothermal bath (allocated only when thermostat is enabled) ---
    double*    th_u     = nullptr;   ///< [3*n_cells] per-cell bulk velocity
    double*    th_acc   = nullptr;   ///< [4] {N, S_pec, E_rot, Z_rot} sums
    // --- mode-sum forcing (allocated only when forcing is enabled) ---
    fc::Mode*  fc_modes = nullptr;   ///< [nmodes] wave table, uploaded per kick
    double*    fc_acc   = nullptr;   ///< [4] {M, Q=sum m v.F, R=sum m F^2}
    // --- GPU-native 2-D quadtree / 3-D octree AMR (allocated when amr.on) ---
    Index*        amr_nodes       = nullptr; ///< [max_nodes] <0: ~leaf_id, >=0: child base
    Index*        amr_node_parent = nullptr; ///< [max_nodes] parent slot in amr_nodes[]
    std::uint8_t* amr_node_slot   = nullptr; ///< [max_nodes] child octant 0..K-1 in parent
    OctreeLeaf*      amr_leaves      = nullptr; ///< [max_cells] active leaf geometry
    OctreeLeaf*      amr_leaves_alt  = nullptr; ///< [max_cells] rebuild ping-pong buffer
    CellSamplingAccumulator*    accum_alt       = nullptr; ///< [max_cells] accum ping-pong buffer
    std::int8_t*  amr_action      = nullptr; ///< [max_cells] +1 split, -1 coarsen, -2 drop, 0 keep
    Index*        amr_leaf_cnt    = nullptr; ///< [max_cells] emitted leaves per old leaf
    Index*        amr_leaf_off    = nullptr; ///< [max_cells+1] ExclusiveSum of amr_leaf_cnt
    Index*        amr_node_cnt    = nullptr; ///< [max_cells] emitted tree nodes per old leaf
    Index*        amr_node_off    = nullptr; ///< [max_cells+1] ExclusiveSum of amr_node_cnt
    Index         amr_n_leaves    = 0;       ///< active leaf count (0 = uniform grid)
    Index         amr_n_nodes     = 0;       ///< used slots in amr_nodes[]
    Index         amr_max_cells   = 0;       ///< Arena leaf capacity
    Index         amr_max_nodes   = 0;       ///< Arena tree-node capacity
    bool          amr_is_2d       = false;   ///< true = 2-D quadtree (K=4), false = 3-D octree (K=8)
    // --- dynamic load balance (allocated only when balance is enabled) ---
    double*    bal_w      = nullptr;   ///< [nxg+nyg+nzg] global per-axis
                                       ///< slab weights (x | y | z packed)
    void*      cub_temp   = nullptr;   ///< cub temp storage (fixed size)
    std::size_t cub_temp_bytes = 0;
};

// Conditional species probabilities for each emitting face in a
// condensable/carrier run. The total emission count already uses flux.
struct InletVelocityCdf {
    double values[6][maxSpeciesCount];
};

template <class Coll>
struct GasDynamicsGpuSolver {
    /// Fill particles 0..n-1: uniform position inside the local block,
    /// Maxwellian velocity at (T0, vdrift), species drawn from gas.cdf,
    /// equilibrium rotational/vibrational energy where enabled.
    /// `tgv_u0 > 0` overlays a 3-D Taylor-Green vortex (one period per
    /// axis, u = u0 sin kx cos ky cos kz, v = -u0 cos kx sin ky cos kz)
    /// and folds the compressible pressure field into a local
    /// temperature at uniform density.
    /// Samples landing inside an analytic body are flagged dead.
    static void init(SimulationParticle* p, Index n, Index ppc,
                     const CartesianBlock& g, const GasMixture& gas,
                     Real T0, const math::Vector<VReal,3>& vdrift, Real tgv_u0,
                     const SurfTable& surf,
                     std::uint64_t seed, cudaStream_t s, bool mixture = false);

    /// Emit `n_emit` inlet particles at tail position.  emit_cnt[f] /
    /// emit_off[f] are device arrays partitioning [0, n_emit) by face.
    /// Each emitted particle is advanced v_n*u*dt along the face normal
    /// (phase spread — prevents the delta-sheet injection artifact).
    /// Emissions landing inside an analytic body are flagged dead.
    static void emit(SimulationParticle* p, Index tail, Index n_emit,
                     const Index* emit_cnt, const Index* emit_off,
                     const CartesianBlock& g, const BoundaryParameters& bc,
                     const GasMixture& gas, const SurfTable& surf,
                     Real dt, std::uint64_t seed, Index step,
                     cudaStream_t s, const InletVelocityCdf* inlet = nullptr);

    /// Free-flight move as a bounded multi-bounce walk: at each segment the
    /// earliest hit among analytic bodies (all periodic images) and physical
    /// faces wins; reflection consumes the remaining sub-time-step.
    /// Leavers get flag |= flag_dead().  When `body_ft` is non-null every
    /// body contact atomically adds the momentum transfer
    /// dp = m*fn*(v_before - v_after) and lever x dp into
    /// body_ft[6b..6b+5] — the gas->body two-way-coupling tally.
    static void move(SimulationParticle* p, Index n, Real dt,
                     const CartesianBlock& g, const BoundaryParameters& bc,
                     const std::array<BoundaryKind,6>& kinds,
                     const GasMixture& gas, const SurfTable& surf,
                     Real fn, double* body_ft,
                     std::uint64_t seed,
                     Index step, cudaStream_t s,
                     const cluster::ClusterSimulationState* clusters = nullptr);

    /// Mark migrants crossing the local block along ONE axis (sequential
    /// per-axis passes let corner-crossers hop rank-by-rank without being
    /// duplicated).  Fills sc.send_idx[(2a+side)*cap] / sc.send_cnt[2a+side].
    static void mark_axis(SimulationParticle* p, Index n, const CartesianBlock& g,
                          int axis, Index cap, SimulationDeviceBuffers& sc,
                          cudaStream_t s);

    /// Pack migrant indices into `buf`; periodic global-edge faces wrap the
    /// position modulo the domain length so the receiver sees in-range data.
    static void pack_migrants(const SimulationParticle* p, const Index* idx,
                              SimulationParticle* buf, Index n, const CartesianBlock& g,
                              int axis, int side, cudaStream_t s);

    /// Append received particles (device buffers) to the tail of p[0..n).
    static void append_raw(SimulationParticle* p, Index n,
                           const SimulationParticle* rlo, Index nlo,
                           const SimulationParticle* rhi, Index nhi, cudaStream_t s);

    /// Compaction: flagged particles are dropped via cub::DeviceSelect::If
    /// into `alt`.  Synchronises `s`, returns the new live count; the caller
    /// swaps cur/alt afterwards.
    static Index compact(const SimulationParticle* cur, SimulationParticle* alt, Index n,
                         SimulationDeviceBuffers& sc, cudaStream_t s);

    /// Compute cell ids of `cur`, radix-sort (cell_id -> perm) pairs, gather
    /// into `alt`, and build the CSR cell ranges (sc.cell_off).
    /// Caller swaps cur/alt afterwards.
    static void sort_by_cell(const SimulationParticle* cur, SimulationParticle* alt, Index n,
                             const CartesianBlock& g, SimulationDeviceBuffers& sc,
                             cudaStream_t s, bool rings = false, bool subcells = false,
                             const Index* ring_ids = nullptr, Index ring_count = 0);

    /// NTC collision step on the SORTED array: one thread per cell walks
    /// its CSR range; scattering/internal exchange via Coll policies.
    static void collide(SimulationParticle* p, const SimulationDeviceBuffers& sc,
                        const CartesianBlock& g, const GasMixture& gas,
                        Real fn, Real dt, std::uint64_t seed, Index step,
                        cudaStream_t s);

    /// Accumulate per-particle samples into sc.accum.  One thread per cell
    /// reduces its CSR range in registers — no atomics (needs sorted array).
    static void sample(const SimulationParticle* p_sorted, const SimulationDeviceBuffers& sc,
                       Index n_cells, cudaStream_t s);

    /// Fold accumulators into macroscopic fields [n_cells][kFieldCount]:
    /// {n, T_tr, ux, uy, uz, T_rot, T_vib, ncoll}, then reset the accumulators
    /// (sigcrmax is kept — it is a running estimate, not a sample).
    /// Density uses the cut-cell flow volume vol*flow_frac[c].
    static void macro(CellSamplingAccumulator* accum, Real* fields,
                      Index n_cells, Real fn, Real vol,
                      const GasMixture& gas, Index nsamples,
                      const float* flow_frac, cudaStream_t s);

    /// Cut-cell flow fraction per cell: 3^3 sub-samples outside every
    /// surface body (1.0 when the table is empty).  Recompute after any
    /// body moves.
    static void flow_frac(float* ff, const CartesianBlock& g, const SurfTable& surf,
                          cudaStream_t s);

    /// Per-cell gas state for point-particle coupling: two-pass moments
    /// (bulk u, peculiar T, real-J thermal/rotational reservoirs, real
    /// mass) plus VSS/Wilke transport quantities — Shin et al. 2024 App.
    /// A.  Needs the SORTED array + CSR cell offsets.
    static void pp_cellstate(const SimulationParticle* p_sorted,
                             const SimulationDeviceBuffers& sc, const CartesianBlock& g,
                             const GasMixture& gas, Real fn,
                             cudaStream_t s);

    /// out[j] = pp_cell[idx[j]] — stage cell states for host download.
    static void pp_gather(const Index* idx, Index n,
                          const pp::GasCellMoments* cs, pp::GasCellMoments* out,
                          cudaStream_t s);

    /// Eq.(14)-(21) mean-field feedback: per deposit, shift the cell's
    /// bulk velocity by du = fnum_s*f*dt_eff/m_cell and rescale peculiar
    /// velocities so the cell's total energy changes by exactly the
    /// demanded amount (rotational energy scaled by its fraction).
    static void pp_feedback(SimulationParticle* p_sorted, const SimulationDeviceBuffers& sc,
                            const pp::InterphaseDeposit* dep, Index ndep,
                            double fnum_s, double dt_eff, cudaStream_t s);

    /// Device-side EMA fold of `sc.pp_cell` into `sc.pp_ema` (`seed=true`
    /// copies `pp_cell` directly on the first coupling step).
    static void pp_ema(const SimulationDeviceBuffers& sc, Index n_cells,
                       double alpha, bool seed, cudaStream_t s);

    /// Full device-resident point-particle integration + per-cell feedback:
    /// integrates `sc.pp_pts[0..n_pp)` on GPU (Singh drag, GSS heat,
    /// ballistic walk with BC & analytic-body bounces), accumulates
    /// per-cell {f, dke, dint} into `sc.pp_cell_buf`, and applies
    /// Eq.(14)-(21) onto `p_sorted` without any PCIe round-trip.
    static void pp_step_device(SimulationParticle* p_sorted, const SimulationDeviceBuffers& sc,
                               Index n_pp, const CartesianBlock& g,
                               const std::array<BoundaryKind,6>& kinds,
                               const GasMixture& gas,
                               const SurfTable& surf,
                               const pp::PointParticleDeviceParameters& prm,
                               bool use_ema, cudaStream_t s);

    /// Isothermal bath pass 1: per-cell mass-weighted bulk velocity into
    /// th_u[3c..3c+2] plus global sums th_acc = {N, S, E_rot, Z_rot} with
    /// S = Σ_c (n_c/(n_c-1))·Σ_p m|c-u|² the Bessel-corrected peculiar-
    /// energy sum (the n/(n-1) fixes the sample-mean bias so cells with
    /// n>=2 contribute an unbiased share; n<2 cells have no measurable
    /// peculiar energy).  Needs the SORTED array + CSR cell offsets.
    static void th_state(const SimulationParticle* p_sorted,
                         const SimulationDeviceBuffers& sc, const CartesianBlock& g,
                         const GasMixture& gas, cudaStream_t s);

    /// Pass 2: v = u_cell + lam*(v - u_cell) and e_rot *= r_int,
    /// e_vib *= r_int — one global factor, preserves every cell's
    /// momentum and bulk kinetic energy exactly.
    static void th_apply(SimulationParticle* p_sorted, Index n,
                         const SimulationDeviceBuffers& sc,
                         double lam, double r_int, cudaStream_t s);

    /// Mode-sum forcing kick + injection measurement: per particle,
    /// F(x) = sum e_i cos(k_i.x + phi_i); accumulate {sum m, sum m v.F,
    /// sum m F^2} into fc_acc[0..2] (pre-kick v), then v += Adt*F.
    /// Works on the live array — no sorting needed, F is analytic in x.
    /// Uniform body-force kick: v += g*dt_eff for every live particle.
    static void body_kick(SimulationParticle* p, Index n, const double g[3],
                          Real dt_eff, cudaStream_t s);

    static void force_kick(SimulationParticle* p, Index n, const SimulationDeviceBuffers& sc,
                           const GasMixture& gas, Index nmodes,
                           float Adt, cudaStream_t s);

    /// Reduce alive-particle sums into out[7] on host (synchronous):
    /// {N, svx, svy, svz, sum 0.5|v|^2, sum e_rot, sum e_vib}.
    static void diagnostics(const SimulationParticle* p, Index n, SimulationDeviceBuffers& sc,
                            double* out7, cudaStream_t s);

    /// Exact cub temp-storage bytes needed for `cap` particles / n_cells.
    static std::size_t cub_temp_bytes(Index cap, Index n_cells,
                                      const SimulationDeviceBuffers& sc,
                                      cudaStream_t s);

    /// Initialise the GPU-native quadtree/octree to the `g.n_cells` Level-0
    /// root cells and compute their initial cut-cell `flow_frac`.
    static void amr_init(SimulationDeviceBuffers& sc, const CartesianBlock& g,
                         const SurfTable& surf, bool is_2d, cudaStream_t s);

    /// Run one GPU-native adaptation pass (refine + coarsen) in-place inside
    /// the Arena buffers: evaluates box/surface/Knudsen criteria on device,
    /// resolves sibling coarsening, scans new leaf/node offsets via CUB,
    /// rebuilds `amr_leaves` & `amr_nodes`, carries over `sigcrmax`, and
    /// refreshes `flow_frac`.  Returns true when the leaf topology changed.
    static bool amr_adapt(SimulationDeviceBuffers& sc, const CartesianBlock& g,
                          const GasMixture& gas, const SurfTable& surf,
                          const AdaptiveMeshParameters& prm, Real fn, Index nsamp,
                          cudaStream_t s);

    /// Fold adaptive leaf accumulators onto the `g.n_cells` root Cartesian
    /// grid (`fields[0 .. g.n_cells * kFieldCount)`) for structured HDF5
    /// output, then reset the leaf accumulators.
    static void amr_macro_to_root(SimulationDeviceBuffers& sc, Real* fields,
                                  const CartesianBlock& g, Real fn,
                                  const GasMixture& gas, Index nsamp,
                                  cudaStream_t s);

    /// Per-axis global-column weight sums for the load-balance
    /// repartitioner: one thread per active cell adds
    /// `cell_cnt[c] + extra` into wx/wy/wz at the GLOBAL column index.
    /// Needs a valid sc.cell_cnt (run after sort_by_cell).  wx/wy/wz are
    /// pre-zeroed device arrays covering the whole global axes.
    static void axis_weights(const SimulationDeviceBuffers& sc, const CartesianBlock& g,
                             float extra, double* wx, double* wy, double* wz,
                             cudaStream_t s,
                             const Index* roots = nullptr, Index ring_count = 0);
};

} // namespace dsmc
