// solver.hpp — top-level orchestration (host, C++23).
//
// Solver<CollisionModel, Exchanger> wires together: grid construction from
// the Cartesian rank topology, one-shot GPU arena (80 % of free VRAM for
// particles + all scratch), and the per-step pipeline
//   emit -> move -> mark -> per-axis NCCL/MPI exchange -> append -> compact
//   -> radix sort by cell -> collide -> sample -> diagnostics / HDF5+XDMF
//
// Ping-pong: the particle array alternates between p_[0] and p_[1];
// compact() and sort_by_cell() write into the idle buffer and swap, so no
// device-to-device copy-back ever happens.
//
// Everything is stream-ordered on the solver stream; the only device->host
// reads are 6 migration counters per step and the diagnostic/output payloads.
#pragma once

#include <cuda_runtime.h>
#include <mpi.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "io/TextFormatting.hpp"
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "numerics/PrecisionTypes.hpp"
#include "memory/DeviceMemoryPool.hpp"
#include "numerics/SolverConcepts.hpp"
#include "kinetics/GasSpecies.hpp"
#include "mesh/CartesianBlock.hpp"
#include "particles/SimulationParticle.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "cuda/GasDynamicsKernels.cuh"
#include "mpi/MpiRuntime.hpp"
#include "mpi/ParticleExchange.hpp"
#include "mpi/LoadBalancer.hpp"
#include "io/SimulationConfig.hpp"
#include "io/ParallelHdf5Writer.hpp"
#include "condensation/ClusterDiagnostics.hpp"
#include "axisymmetry/AxisymmetricDomain.hpp"
#include "multiphase/PointParticleSystem.hpp"
#include "turbulence/SpectralForcing.hpp"

namespace dsmc {

/// Mixture Maxwellian efflux through a unit-area face [particles/(m^2 s)]:
/// sum over species of (frac_s * n_in) * flux(m_s, T, u_n).
inline Real inlet_flux_mixture(const GasMixture& gas, Real n_in, Real T,
                               Real u_n, double* cdf = nullptr) {
    Real phi = 0;
    for (std::uint8_t s = 0; s < gas.n; ++s) {
        const Real w = (s == 0) ? gas.cdf[0]
                                : gas.cdf[s] - gas.cdf[s - 1];
        phi += w * inlet_flux(n_in, T, gas.sp[s].mass, u_n);
        if (cdf) cdf[s] = phi;
    }
    if (cdf && phi > 0)
        for (int s = 0; s < gas.n; ++s) cdf[s] /= phi;
    return phi;
}

template <class Coll, AxisExchangeBackend Ex>
class DsmcSimulation {
public:
    DsmcSimulation(const SimulationConfig& cfg, MpiRuntime& mpi, MPI_Comm cart,
           const std::array<int,3>& dims,
           const std::array<int,3>& coords,
           Ex& exch, cudaStream_t stream)
        : cfg_(cfg), mpi_(mpi), cart_(cart), ex_(exch), s_(stream) {
        surf_ = cfg.surf;
        particle_seed_ = cfg.seed;
        if (cfg.axisymmetric) rings_ = std::make_unique<axis::AxisymmetricDomain>();
        if (cfg.cluster.on || rings_) {
            state_ = std::make_unique<cluster::ClusterSimulationState>();
            if (cfg.cluster.on) cluster_ = state_.get();
            particle_seed_ += 0x94d049bb133111ebULL * mpi_.rank();
        }
        build_grid(dims, coords);
        bal_next_ = cfg_.bal.every > 0 ? cfg_.bal.every : 1 << 30;
        if (cfg_.fc.on) {
            const std::uint64_t fs =
                cfg_.fc.seed ? cfg_.fc.seed : cfg_.seed;
            fc_modes_ = fc::build_modes(g_, cfg_.fc.kmin, cfg_.fc.kmax,
                                        cfg_.fc.chi, cfg_.fc.nmodes, fs,
                                        cfg_.fc.stripes);
            fc_rng_.seed(fs + 0x9e3779b9ULL);
            if (fc_modes_.empty())
                throw std::runtime_error(
                    "forcing: no commensurate modes in the k band");
        }
        upload_stl();            // device copies + pointer patch into surf_
        upload_cond();           // conduction meshes + temperature fields
        allocate();
        init_particles();
        using Ops = GasDynamicsGpuSolver<Coll>;
        if (cfg_.amr.on) {
            const bool is_2d = (g_.n_global[2] == 1 &&
                                cfg_.bc_kind[4] == BoundaryKind::Periodic &&
                                cfg_.bc_kind[5] == BoundaryKind::Periodic);
            amr_prm_.max_level  = cfg_.amr.max_level;
            amr_prm_.surf_level = cfg_.amr.surf_level;
            amr_prm_.surf_band  = static_cast<float>(cfg_.amr.surf_band);
            amr_prm_.kn_split   = static_cast<float>(cfg_.amr.kn_split);
            amr_prm_.kn_merge   = static_cast<float>(cfg_.amr.kn_merge);
            amr_prm_.min_ppc    = cfg_.amr.min_ppc;
            amr_prm_.is_2d      = is_2d ? 1 : 0;
            amr_prm_.n_boxes    = cfg_.amr.n_boxes;
            for (int b = 0; b < cfg_.amr.n_boxes; ++b)
                amr_prm_.boxes[b] = cfg_.amr.boxes[b];
            Ops::amr_init(sc_, g_, surf_, is_2d, s_);
            for (int l = 0; l < cfg_.amr.max_level; ++l)
                if (!Ops::amr_adapt(sc_, g_, cfg_.gas, surf_, amr_prm_,
                                    fn_, 0, s_))
                    break;
            if (mpi_.is_root())
                std::fprintf(stderr,
                    "[dsmc] GPU-native %s AMR on: max_level=%d "
                    "initial_leaves=%d/%d (root=%d) every=%d\n",
                    is_2d ? "2-D quadtree" : "3-D octree",
                    cfg_.amr.max_level, sc_.amr_n_leaves, sc_.amr_max_cells,
                    g_.n_cells, cfg_.amr.every);
        } else if (!rings_) {
            Ops::flow_frac(sc_.flow_frac, g_, surf_, s_);
        }
        if (cfg_.pp.on) {
            pp::PointParticleConfig pc;
            pc.on = true;
            pc.file = cfg_.pp.file; pc.every = cfg_.pp.every;
            pc.feedback = cfg_.pp.feedback; pc.drag = cfg_.pp.drag;
            pc.drag_table = cfg_.pp.drag_table;
            pc.temperature = cfg_.pp.temperature;
            pc.heat = cfg_.pp.heat; pc.heat_table = cfg_.pp.heat_table;
            pc.dem = cfg_.pp.dem;
            pc.kn = cfg_.pp.kn; pc.kt = cfg_.pp.kt;
            pc.gn = cfg_.pp.gn; pc.gt = cfg_.pp.gt; pc.mu = cfg_.pp.mu;
            pc.fnum_s = cfg_.pp.fnum_s;
            for (int i = 0; i < 3; ++i) pc.gravity[i] = cfg_.pp.gravity[i];
            pc.smooth = cfg_.pp.smooth; pc.sigma = cfg_.pp.sigma;
            pc.surf = cfg_.pp.surf; pc.surf_e = cfg_.pp.surf_e;
            pc.max_pp = cfg_.pp.max_pp; pc.traj = cfg_.pp.traj;
            pc.traj_every = cfg_.pp.traj_every;
            pc.h5_prefix = cfg_.pp.h5_prefix;
            pc.h5_every  = cfg_.pp.h5_every;
            ppsys_.init(pc, g_, dims, kinds_, cart_, surf_, cfg_.stl,
                        cfg_.gas);
            pp_dev_mode_ = (mpi_.size() == 1 && !pc.dem && pc.drag == 1 &&
                            (!pc.temperature || pc.heat == 1) &&
                            static_cast<Index>(ppsys_.pts.size()) <= pc.max_pp);
            if (pp_dev_mode_) {
                pp_n_dev_ = static_cast<Index>(ppsys_.pts.size());
                if (pp_n_dev_ > 0)
                    cudaMemcpyAsync(sc_.pp_pts, ppsys_.pts.data(),
                                    pp_n_dev_ * sizeof(pp::PointParticle),
                                    cudaMemcpyHostToDevice, s_);
                cudaMemsetAsync(sc_.pp_diag, 0, 4 * sizeof(double), s_);
                cudaStreamSynchronize(s_);
            }
            if (mpi_.is_root() && !pc.traj.empty()) {
                pp_traj_.open(pc.traj);
                pp_traj_ << "step,time,id,x,y,z,vx,vy,vz,T\n";
            }
            if (mpi_.is_root())
                std::fprintf(stderr,
                    "[dsmc] point-particle coupling on: %lld particles, "
                    "every=%d drag=%s heat=%s dem=%d feedback=%d\n",
                    static_cast<long long>(ppsys_.nactive), pc.every,
                    pc.drag == 1 ? "singh" : "table",
                    !pc.temperature ? "off" : (pc.heat == 1 ? "gss" : "table"),
                    pc.dem ? 1 : 0, pc.feedback);
        }
        if (cfg_.th.on && mpi_.is_root()) {
            if (cfg_.th.type == 1)
                std::fprintf(stderr,
                    "[dsmc] thermostat on: T0=%.1f K type=berendsen "
                    "every=%d tau=%.3e s\n",
                    cfg_.th.T0, cfg_.th.every,
                    static_cast<double>(cfg_.th.tau));
            else
                std::fprintf(stderr,
                    "[dsmc] thermostat on: T0=%.1f K type=rescale "
                    "every=%d\n",
                    cfg_.th.T0, cfg_.th.every);
        }
        if (cfg_.fc.on && mpi_.is_root()) {
            std::fprintf(stderr,
                "[dsmc] forcing on: %zu modes k/k0 in [%.2f,%.2f] "
                "chi=%.2f eps=%.3e m^2/s^3 every=%d%s\n",
                fc_modes_.size(), cfg_.fc.kmin, cfg_.fc.kmax,
                cfg_.fc.chi, cfg_.fc.eps, cfg_.fc.every,
                cfg_.fc.tau > 0 ? " (OU phases)" : " (static field)");
            if (!cfg_.th.on)
                std::fprintf(stderr,
                    "[dsmc] WARNING: forcing without thermostat — T will "
                    "drift, no statistically stationary state\n");
        }
        if (cfg_.bf.on && mpi_.is_root())
            std::fprintf(stderr,
                "[dsmc] body_force on: g=(%.3e %.3e %.3e) m/s^2 "
                "every=%d\n",
                cfg_.bf.g[0], cfg_.bf.g[1], cfg_.bf.g[2], cfg_.bf.every);
    }
    DsmcSimulation(const DsmcSimulation&) = delete;
    DsmcSimulation& operator=(const DsmcSimulation&) = delete;
    ~DsmcSimulation() = default;

    Index active_cells() const {
        if (rings_) return rings_->cells;
        return sc_.amr_n_leaves > 0 ? sc_.amr_n_leaves : g_.n_cells;
    }

    // ------------------------------------------------------------------ run
    void run() {
        using Ops = GasDynamicsGpuSolver<Coll>;
        const auto& c = cfg_;

        for (step_ = 1; step_ <= c.steps; ++step_) {
            auto lap = [&, this](int ph) {
                cudaStreamSynchronize(s_);
                const auto now = clk::now();
                phase_ms_[ph] += std::chrono::duration<double, std::milli>(
                    now - lap_t_).count();
                lap_t_ = now;
            };
            lap_t_ = clk::now();
            if (rings_) {
                int fresh = rings_->emit(c, g_, cur_, *state_, n_, particle_seed_, step_, s_);
                n_ += fresh;
                lap(0);
                n_ = axis::move(cur_, alt_, *state_, n_, fresh, g_, c.axis, bc_params_,
                                kinds_, c.gas, c.radial_weight, c.dt, particle_seed_,
                                step_, sc_.send_idx, rings_->buf, s_);
                lap(1);
                // Flight already compacted and applied the radial change.
                if (mpi_.size() > 1) migrate_settled();
            } else {
                emit_inlets();                lap(0);
                if (surf_.n)
                    cudaMemsetAsync(sc_.body_ft, 0,
                                    6 * kMaxBodies * sizeof(double), s_);
                Ops::move(cur_, n_, c.dt, g_, bc_params_, kinds_,
                          c.gas, surf_, fn_, sc_.body_ft,
                          particle_seed_, step_, s_, cluster_); lap(1);
                migrate();
            }
            lap(2);
            const Index nc = active_cells();
            Ops::sort_by_cell(cur_, alt_, n_, g_, sc_, s_, c.axisymmetric, c.collision_subcells,
                              rings_ ? rings_->ids : nullptr, nc);
            if (state_) state_->gather(sc_.perm_s, n_, s_);
            std::swap(cur_, alt_);            lap(3);
            if (cluster_) {
                cluster_->step(cur_, alt_, sc_.cell_off, sc_.cell_cnt, nc,
                               sc_.flow_frac, fn_ / g_.cell_vol, c.dt,
                               particle_seed_, step_, s_, rings_ ? rings_->buf.density : nullptr);
                n_ = cluster_->size(sc_.cell_off, nc, s_);
            } else if (rings_) {
                axis::collide(cur_, state_->cur, sc_, nc, rings_->buf.density, c.gas,
                              c.collision_model == "vss", c.dt, particle_seed_, step_, s_,
                              c.collision_subcells);
            } else {
                Ops::collide(cur_, sc_, g_, c.gas, fn_, c.dt, c.seed, step_, s_);
            }
            lap(4);

            // point-particle coupling (end-of-step fix, SPARTA order):
            // needs the sorted array + cell_off that collide just used
            if (ppsys_.cfg.on && step_ % cfg_.pp.every == 0)
                pp_step();
            // isothermal bath — same sorted-array window, after pp so the
            // bath also absorbs the feedback's thermal bookkeeping
            if (cfg_.th.on && step_ % cfg_.th.every == 0)
                thermo_step();
            // velocity forcing — analytic in x, does not need sorted order
            if (cfg_.fc.on && step_ % cfg_.fc.every == 0)
                force_step();
            // uniform body force — constant pressure-gradient drive,
            // balanced by wall friction, no energetics controller
            if (cfg_.bf.on && step_ % cfg_.bf.every == 0) {
                double dt = cfg_.bf.every * cfg_.dt;
                if (cluster_) {
                    auto a = cfg_.bf.g;
                    cluster_->accelerate(cur_, n_, {a[0]*dt, a[1]*dt, a[2]*dt}, s_);
                } else Ops::body_kick(cur_, n_, cfg_.bf.g, dt, s_);
            }

            if (step_ % c.sample_every == 0) {
                if (cluster_) sample_clusters();
                else if (rings_) axis::sample(cur_, state_->cur, sc_.cell_off, nc, c.gas,
                                              rings_->buf.sum, true, s_);
                else Ops::sample(cur_, sc_, nc, s_);
                ++nsamp_;
            }
            if (cfg_.amr.on && cfg_.amr.every > 0 &&
                step_ % cfg_.amr.every == 0 &&
                step_ % c.output_every != 0) {
                Ops::amr_adapt(sc_, g_, c.gas, surf_, amr_prm_, fn_,
                               std::max<Index>(nsamp_, 1), s_);
            }
            lap(5);
            if (step_ % c.diag_every == 0)    diagnostics();
            if (step_ % c.output_every == 0)  write_output();
            // repartition at output steps only: the sampling window just
            // closed (accum reset inside write_output), so the state
            // restart below never truncates a frame's statistics
            if (cfg_.bal.on && mpi_.size() > 1 && step_ >= bal_next_ &&
                step_ % c.output_every == 0)
                balance_tick();
            if (ppsys_.cfg.traj_every > 0 &&
                step_ % cfg_.pp.traj_every == 0) {
                sync_pp_to_host();
                ppsys_.dump_traj(pp_traj_, step_, step_ * cfg_.dt);
            }
            if (ppsys_.cfg.h5_every > 0 && !ppsys_.cfg.h5_prefix.empty() &&
                step_ % cfg_.pp.h5_every == 0) {
                sync_pp_to_host();
                ppsys_.dump_h5(cfg_.pp.h5_prefix, step_, step_ * cfg_.dt);
            }
            advance_bodies();
            // solid conduction: multirate window — every cond_every_
            // steps reduce the deposition ledgers and take one implicit
            // FEM step on the replicated host mirror (collective-safe:
            // identical surf state on every rank)
            if (cond_every_ > 0 && step_ % cond_every_ == 0)
                update_conduction();
            // cut-cell volumes follow any body that actually moved
            for (std::uint8_t b = 0; b < surf_.n; ++b)
                if (surf::moves(surf_.body[b])) {
                    if (cfg_.amr.on)
                        Ops::amr_adapt(sc_, g_, c.gas, surf_, amr_prm_, fn_,
                                       std::max<Index>(nsamp_, 1), s_);
                    else
                        Ops::flow_frac(sc_.flow_frac, g_, surf_, s_);
                    break;
                }
        }
        // final output if the cadence missed the last step
        if (c.steps % c.output_every != 0) {
            if (cluster_ || rings_) step_ = c.steps;
            write_output();
        }
    }

private:
    // -------------------------------------------------------------- setup --

    /// Upload every Stl body's mesh arrays to the device and patch the
    /// device pointers into surf_.body[b] (the table is passed to kernels
    /// by value, so the pointers must already be device-side).  Called
    /// once — STL fields are immutable even for moving bodies (the rigid
    /// transform lives in to_local).
    void upload_stl() {
        for (std::uint8_t b = 0; b < surf_.n; ++b) {
            ImmersedBody& bd = surf_.body[b];
            if (static_cast<SurfaceShape>(bd.shape) != SurfaceShape::Stl) continue;
            const surf::TriangulatedSurface& m = cfg_.stl[bd.mesh];
            StlDevice d;
            const std::size_t noff = m.vox_off.size() * sizeof(int);
            const std::size_t ntr  = m.vox_tris.size() * sizeof(int);
            cudaMalloc(reinterpret_cast<void**>(&d.sdf),
                       m.sdf.size() * sizeof(float));
            cudaMemcpy(d.sdf, m.sdf.data(),
                       m.sdf.size() * sizeof(float),
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.vox_off), noff);
            cudaMemcpy(d.vox_off, m.vox_off.data(), noff,
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.vox_tris), ntr);
            cudaMemcpy(d.vox_tris, m.vox_tris.data(), ntr,
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.tris),
                       m.tris.size() * sizeof(float));
            cudaMemcpy(d.tris, m.tris.data(),
                       m.tris.size() * sizeof(float),
                       cudaMemcpyHostToDevice);
            bd.sdf      = d.sdf;
            bd.vox_off  = d.vox_off;
            bd.vox_tris = d.vox_tris;
            bd.tris     = d.tris;
            stl_dev_.push_back(std::move(d));
        }
    }

    /// Upload every conductive body's mesh arrays + the initial
    /// temperature field (uniform at body.T) to the device and patch the
    /// pointers into surf_.body[b].  The device buffers persist for the
    /// run; update_conduction() refreshes only the cond_T contents.
    void upload_cond() {
        cond_host_T_.resize(cfg_.cond.size());
        for (std::uint8_t b = 0; b < surf_.n; ++b) {
            ImmersedBody& bd = surf_.body[b];
            if (bd.cond < 0) continue;
            const surf::ThermalConductionMesh& cm = cfg_.cond[bd.cond];
            const int nn = cm.nnode();
            CondDevice d;
            const std::size_t nb  = cm.nodes.size() * sizeof(float);
            const std::size_t nbf = cm.bfaces.size() * sizeof(int);
            const std::size_t nof = cm.fvox_off.size() * sizeof(int);
            const std::size_t nli = cm.fvox_list.size() * sizeof(int);
            cudaMalloc(reinterpret_cast<void**>(&d.nodes), nb);
            cudaMemcpy(d.nodes, cm.nodes.data(), nb,
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.bfaces), nbf);
            cudaMemcpy(d.bfaces, cm.bfaces.data(), nbf,
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.fvox_off), nof);
            cudaMemcpy(d.fvox_off, cm.fvox_off.data(), nof,
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.fvox_list), nli);
            cudaMemcpy(d.fvox_list, cm.fvox_list.data(), nli,
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.T),
                       nn * sizeof(float));
            std::vector<float> t0(nn, bd.T);
            cudaMemcpy(d.T, t0.data(), nn * sizeof(float),
                       cudaMemcpyHostToDevice);
            cudaMalloc(reinterpret_cast<void**>(&d.q),
                       nn * sizeof(double));
            cudaMemset(d.q, 0, nn * sizeof(double));
            bd.cond_nodes     = d.nodes;
            bd.cond_bfaces    = d.bfaces;
            bd.cond_fvox_off  = d.fvox_off;
            bd.cond_fvox_list = d.fvox_list;
            bd.cond_T         = d.T;
            bd.cond_q         = d.q;
            bd.cond_nnode     = nn;
            bd.cond_nface     = cm.nface();
            bd.cond_dim       = static_cast<std::uint8_t>(cm.dim);
            for (int i = 0; i < 3; ++i) {
                bd.cond_fvox_n[i]  = cm.fvox_n[i];
                bd.cond_fvox_lo[i] = cm.fvox_lo[i];
            }
            bd.cond_fvox_dx = cm.fvox_dx;
            cond_host_T_[bd.cond].assign(nn, bd.T);
            cond_dev_.push_back(std::move(d));
        }
        // enable the multirate window only when some body conducts;
        // cond_every = 0 means "one quasi-static solve at the last step"
        bool any = false;
        for (std::uint8_t b = 0; b < surf_.n; ++b)
            if (surf_.body[b].cond >= 0) any = true;
        cond_every_ = any ? (cfg_.cond_every > 0 ? cfg_.cond_every
                                               : cfg_.steps) : 0;
    }

    /// Multirate solid conduction: after cond_every_ DSMC steps the
    /// nodal deposition ledgers are reduced across ranks and one
    /// backward-Euler FEM step advances the replicated host mirror of
    /// the temperature field; the update is uploaded to the device.
    /// Unconditional cadence on identical replicated state -> every rank
    /// reaches the Allreduce in the same sequence.
    void update_conduction() {
        const double dtw = static_cast<double>(cond_every_) * cfg_.dt;
        for (std::uint8_t b = 0; b < surf_.n; ++b) {
            ImmersedBody& bd = surf_.body[b];
            if (bd.cond < 0) continue;
            const surf::ThermalConductionMesh& cm = cfg_.cond[bd.cond];
            const int nn = cm.nnode();
            std::vector<double> q(nn);
            cudaMemcpyAsync(q.data(), bd.cond_q, nn * sizeof(double),
                            cudaMemcpyDeviceToHost, s_);
            cudaMemsetAsync(bd.cond_q, 0, nn * sizeof(double), s_);
            cudaStreamSynchronize(s_);
            MPI_Allreduce(MPI_IN_PLACE, q.data(), nn, MPI_DOUBLE,
                          MPI_SUM, MPI_COMM_WORLD);
            auto& T = cond_host_T_[bd.cond];
            const int it = surf::cond_solve_step(cm, T, q, dtw);
            std::vector<float> tf(T.begin(), T.end());
            cudaMemcpyAsync(const_cast<float*>(bd.cond_T), tf.data(),
                            nn * sizeof(float), cudaMemcpyHostToDevice,
                            s_);
            if (mpi_.is_root()) {
                const double qsum = std::accumulate(q.begin(), q.end(),
                                                    0.0);
                const double tmin = *std::min_element(T.begin(), T.end());
                const double tmax = *std::max_element(T.begin(), T.end());
                std::fprintf(stderr,
                    "  cond body%u: cg=%d  Qwin=%+.4e J  "
                    "Tsurf=[%.2f, %.2f] K\n",
                    static_cast<unsigned>(b), it, qsum, tmin, tmax);
                // periodic nodal-field snapshot for post-processing:
                // <output_prefix>_cond_b<b>_<step>.csv rows are
                // "x,y,z,T" in body-local coordinates
                if (cfg_.cond_out_every > 0 &&
                    step_ % cfg_.cond_out_every == 0) {
                    const std::string path = fmt::format(
                        "{}_cond_b{}_{:07d}.csv", cfg_.output_prefix,
                        static_cast<unsigned>(b), step_);
                    std::ofstream f(path);
                    f << "x,y,z,T\n";
                    for (int i = 0; i < nn; ++i)
                        f << cm.nodes[3*i] << ',' << cm.nodes[3*i+1]
                          << ',' << cm.nodes[3*i+2] << ',' << T[i]
                          << '\n';
                }
            }
        }
    }

    /// Refresh g_.i0 / n_local / lo / hi / n_cells and the HDF5 slab
    /// descriptors from the current per-axis cut tables.  Shared by
    /// build_grid() (uniform cuts) and balance_tick() (moved cuts).
    void apply_bounds() {
        const auto& c = cfg_;
        for (std::size_t d = 0; d < 3; ++d) {
            g_.i0[d]      = cuts_[d][static_cast<std::size_t>(coords_[d])];
            g_.n_local[d] = cuts_[d][static_cast<std::size_t>(coords_[d]) + 1]
                            - g_.i0[d];
            g_.lo[d] = c.lo[d] + g_.i0[d] * g_.dx[d];
            g_.hi[d] = g_.lo[d] + g_.n_local[d] * g_.dx[d];
        }
        g_.n_cells = g_.n_local[0] * g_.n_local[1] * g_.n_local[2];
        for (std::size_t d = 0; d < 3; ++d) {
            goff_[d]  = g_.i0[d];
            ldims_[d] = g_.n_local[d];
        }
    }

    void build_grid(const std::array<int,3>& dims,
                    const std::array<int,3>& coords) {
        const auto& c = cfg_;
        dims_ = dims; coords_ = coords;
        for (std::size_t d = 0; d < 3; ++d) {
            g_.glo[d] = c.lo[d];  g_.ghi[d] = c.hi[d];
            g_.dx[d]  = (c.hi[d] - c.lo[d]) / c.cells[d];
            g_.inv_dx[d] = 1.0 / g_.dx[d];
            g_.n_global[d] = c.cells[d];
            // uniform start-up partition: first rem ranks take one extra
            // cell — expressed as the initial cut table so load balancing
            // can move the boundaries later.
            const Index base = c.cells[d] / dims[d];
            const Index rem  = c.cells[d] % dims[d];
            cuts_[d].resize(static_cast<std::size_t>(dims[d]) + 1);
            bal_caps_[d].resize(static_cast<std::size_t>(dims[d]));
            for (int cidx = 0; cidx <= dims[d]; ++cidx)
                cuts_[d][cidx] = cidx * base + std::min<Index>(cidx, rem);
            // Per-slab growth caps for the cell buffers — derived from the
            // uniform split formula so every rank computes identical caps.
            // A slab may grow by up to `grow`x its initial width; when the
            // balancer is off (or the axis undecomposed) the cap is the
            // current width exactly -> zero memory overhead.
            for (int cidx = 0; cidx < dims[d]; ++cidx) {
                const Index iw = cuts_[d][cidx + 1] - cuts_[d][cidx];
                bal_caps_[d][cidx] = (cfg_.bal.on && dims[d] > 1)
                    ? std::max(iw, std::min(c.cells[d],
                         static_cast<Index>(std::ceil(iw * cfg_.bal.grow))))
                    : iw;
            }
            ncap_[d] = bal_caps_[d][static_cast<std::size_t>(coords[d])];
        }
        n_cells_cap_ = ncap_[0] * ncap_[1] * ncap_[2];
        bal_off_[0] = 0;
        bal_off_[1] = g_.n_global[0];
        bal_off_[2] = g_.n_global[0] + g_.n_global[1];
        bal_w_n_    = bal_off_[2] + g_.n_global[2];
        apply_bounds();
        g_.cell_vol = g_.dx[0] * g_.dx[1] * g_.dx[2];

        // faces: physical vs internal vs periodic-edge
        for (std::size_t d = 0; d < 3; ++d) {
            const bool per = c.bc_kind[2*d] == BoundaryKind::Periodic &&
                             c.bc_kind[2*d+1] == BoundaryKind::Periodic;
            const bool edge_lo = coords[d] == 0;
            const bool edge_hi = coords[d] == static_cast<Index>(dims[d]) - 1;
            int lo = MPI_PROC_NULL, hi = MPI_PROC_NULL;
            mpi_.cart_neighbors(cart_, static_cast<int>(d), lo, hi);
            nb_[d][0] = lo; nb_[d][1] = hi;
            for (int side = 0; side < 2; ++side) {
                const std::size_t f = 2 * d + side;
                const bool edge = side == 0 ? edge_lo : edge_hi;
                g_.phys_face[f] = edge && !per;
                g_.wrap_face[f] = edge && per;   // used at pack time
            }
        }
        // output slab description
        for (std::size_t d = 0; d < 3; ++d)
            gdims_[d] = g_.n_global[d];
        for (std::size_t f = 0; f < 6; ++f) {
            kinds_[f]         = c.bc_kind[f];
            bc_params_.T[f]   = c.bc[f].T;
            bc_params_.vel[f] = c.bc[f].vel;
            bc_params_.n_in[f]= c.bc[f].n_in;
            bc_params_.alpha[f]= c.bc[f].alpha;
        }
    }

    // memory: one arena = 80 % of free VRAM minus mesh share.  Every buffer
    // below is carved once; nothing allocates at run time.
    void allocate() {
        std::size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        // Root-cell arrays are padded to the largest block this rank may
        // ever own (n_cells_cap_ = ncap product); with balance off that
        // equals n_cells exactly — zero memory overhead.
        const Index root_cap = std::max(n_cells_cap_, g_.n_cells);
        const Index cell_cap = cfg_.amr.on
            ? (cfg_.amr.max_cells > 0
                   ? std::max(cfg_.amr.max_cells, root_cap)
                   : std::max<Index>(8 * root_cap, 4096))
            : root_cap;
        cell_cap_ = cell_cap;
        const Index node_cap = cfg_.amr.on ? (4 * cell_cap) : 0;

        std::size_t cell_bytes =
            static_cast<std::size_t>(cell_cap) *
                (sizeof(CellSamplingAccumulator) + sizeof(Index) * 2 + sizeof(float)) +
            static_cast<std::size_t>(root_cap) * (sizeof(Real) * macroscopicFieldCount);
        if (cfg_.amr.on) {
            cell_bytes +=
                static_cast<std::size_t>(node_cap) *
                    (2 * sizeof(Index) + sizeof(std::uint8_t)) +
                static_cast<std::size_t>(cell_cap) *
                    (2 * sizeof(OctreeLeaf) + sizeof(CellSamplingAccumulator) +
                     sizeof(std::int8_t) + 4 * sizeof(Index));
        }
        if (cfg_.pp.on)
            cell_bytes += static_cast<std::size_t>(root_cap) *
                              (2 * sizeof(pp::GasCellMoments) +
                               5 * sizeof(double)) +
                cfg_.pp.max_pp * (sizeof(pp::GasCellMoments) + sizeof(Index) +
                                  sizeof(pp::InterphaseDeposit) +
                                  sizeof(pp::PointParticle)) +
                8 * sizeof(double);
        if (cfg_.th.on)
            cell_bytes += static_cast<std::size_t>(cell_cap) * 3 * sizeof(double)
                          + 8 * sizeof(double);
        if (cfg_.fc.on)
            cell_bytes += fc_modes_.size() * sizeof(fc::Mode)
                          + 4 * sizeof(double);
        if (cfg_.bal.on)
            cell_bytes += static_cast<std::size_t>(bal_w_n_) * sizeof(double);
        if (rings_) cell_bytes += axis::AxisymmetricDomain::storage(cell_cap, g_.n_global[1], cfg_);
        if (cluster_)
            cell_bytes += cluster::ClusterSimulationState::per_cell(cfg_.gas.n > 1) * cell_cap +
                          sizeof(double) * cluster::csd_size(cfg_.csd_stations);
        std::size_t budget = static_cast<std::size_t>(0.80 * free_b);
        budget = (budget > cell_bytes) ? budget - cell_bytes : budget / 4;

        // bytes per particle slot: cur + alt + sbuf_lo + sbuf_hi +
        // rlo + rhi = 6xParticle + send_idx 6x4B + cell_id/perm 4x4B
        const std::size_t wire = state_ ? sizeof(cluster::ClusterParticlePacket) : sizeof(SimulationParticle);
        const std::size_t per_slot = 2 * sizeof(SimulationParticle) + 4 * wire +
            10 * sizeof(Index) + (cluster_ ? cluster::ClusterSimulationState::per_slot() :
                                  rings_ ? 2 * sizeof(cluster::ClusterParticleState) : 0);
        cap_ = static_cast<Index>(budget / per_slot);
        if (cfg_.max_particles > 0)
            cap_ = std::min(cap_, cfg_.max_particles);
        // uniform capacity across ranks so a recv never overflows
        {
            Index gm = cap_;
            MPI_Allreduce(&cap_, &gm, 1, MPI_INT32_T, MPI_MIN,
                          MPI_COMM_WORLD);
            cap_ = gm;
        }
        // cub temp: query the exact bytes for this capacity with a null
        // scratch (sizing calls perform no work and never dereference)
        SimulationDeviceBuffers nullsc{};
        const std::size_t cub_bytes =
            GasDynamicsGpuSolver<Coll>::cub_temp_bytes(cap_, cell_cap, nullsc, s_);

        if (state_)
            cell_bytes += cluster::ClusterSimulationState::fixed(cap_, cell_cap, cfg_.cluster,
                                                    cluster_ && cfg_.gas.n > 1);
        if (rings_) cell_bytes += axis::AxisymmetricBuffers::scan_storage(cap_);
        arena_ = std::make_unique<DeviceMemoryPool>(
            per_slot * static_cast<std::size_t>(cap_) + cell_bytes
            + cub_bytes + (1 << 20));

        p_[0]       = arena_->allocate<SimulationParticle>(cap_);
        p_[1]       = arena_->allocate<SimulationParticle>(cap_);
        cur_ = p_[0];  alt_ = p_[1];
        auto payload = [&] {
            return static_cast<SimulationParticle*>(arena_->allocateBytes(wire * cap_));
        };
        sc_.sbuf_lo = payload();
        sc_.sbuf_hi = payload();
        rlo_ = payload();
        rhi_ = payload();
        if (cluster_)
            cluster_->allocate(*arena_, cfg_.cluster, cap_, cell_cap, s_,
                               cluster::csd_size(cfg_.csd_stations), cfg_.gas);
        else if (rings_) state_->allocate_transport(*arena_, cap_);
        if (rings_) rings_->allocate(*arena_, cap_, cell_cap, g_.n_global[1], cfg_);
        sc_.cell_id   = arena_->allocate<Index>(cap_);
        sc_.cell_id_s = arena_->allocate<Index>(cap_);
        sc_.perm      = arena_->allocate<Index>(cap_);
        sc_.perm_s    = arena_->allocate<Index>(cap_);
        sc_.send_idx  = arena_->allocate<Index>(6 * cap_);
        sc_.send_cnt  = arena_->allocate<Index>(6);
        sc_.emit_cnt  = arena_->allocate<Index>(6);
        sc_.emit_off  = arena_->allocate<Index>(6);
        sc_.cell_off  = arena_->allocate<Index>(cell_cap + 1);
        sc_.cell_cnt  = arena_->allocate<Index>(cell_cap);
        sc_.accum     = arena_->allocate<CellSamplingAccumulator>(cell_cap);
        sc_.d_diag    = arena_->allocate<double>(8);
        sc_.body_ft   = arena_->allocate<double>(6 * kMaxBodies);
        sc_.flow_frac = arena_->allocate<float>(cell_cap);
        if (cfg_.amr.on) {
            sc_.amr_max_cells   = cell_cap;
            sc_.amr_max_nodes   = node_cap;
            sc_.amr_nodes       = arena_->allocate<Index>(node_cap);
            sc_.amr_node_parent = arena_->allocate<Index>(node_cap);
            sc_.amr_node_slot   = arena_->allocate<std::uint8_t>(node_cap);
            sc_.amr_leaves      = arena_->allocate<OctreeLeaf>(cell_cap);
            sc_.amr_leaves_alt  = arena_->allocate<OctreeLeaf>(cell_cap);
            sc_.accum_alt       = arena_->allocate<CellSamplingAccumulator>(cell_cap);
            sc_.amr_action      = arena_->allocate<std::int8_t>(cell_cap);
            sc_.amr_leaf_cnt    = arena_->allocate<Index>(cell_cap);
            sc_.amr_leaf_off    = arena_->allocate<Index>(cell_cap + 1);
            sc_.amr_node_cnt    = arena_->allocate<Index>(cell_cap);
            sc_.amr_node_off    = arena_->allocate<Index>(cell_cap + 1);
        }
        if (cfg_.pp.on) {
            sc_.pp_cell     = arena_->allocate<pp::GasCellMoments>(root_cap);
            sc_.pp_ema      = arena_->allocate<pp::GasCellMoments>(root_cap);
            sc_.pp_gather   = arena_->allocate<pp::GasCellMoments>(cfg_.pp.max_pp);
            sc_.pp_idx      = arena_->allocate<Index>(cfg_.pp.max_pp);
            sc_.pp_dep      = arena_->allocate<pp::InterphaseDeposit>(cfg_.pp.max_pp);
            sc_.pp_pts      = arena_->allocate<pp::PointParticle>(cfg_.pp.max_pp);
            sc_.pp_cell_buf = arena_->allocate<double>(5 * root_cap);
            sc_.pp_diag     = arena_->allocate<double>(4);
        }
        if (cfg_.th.on) {
            sc_.th_u   = arena_->allocate<double>(3 * cell_cap);
            sc_.th_acc = arena_->allocate<double>(cluster_ && cfg_.gas.n > 1 ? 6 : 5);
        }
        if (cfg_.fc.on) {
            sc_.fc_modes = arena_->allocate<fc::Mode>(fc_modes_.size());
            sc_.fc_acc   = arena_->allocate<double>(4);
        }
        if (cfg_.bal.on)
            sc_.bal_w = arena_->allocate<double>(bal_w_n_);
        fields_dev_   = arena_->allocate<Real>(macroscopicFieldCount * root_cap);
        sc_.cub_temp_bytes = cub_bytes;
        sc_.cub_temp = arena_->allocateBytes(cub_bytes + 256);

        if constexpr (requires { ex_.attachRecv(rlo_, rhi_, cap_, wire); })
            ex_.attachRecv(rlo_, rhi_, cap_, wire);
        else {
            if (state_) throw std::runtime_error("exchange backend lacks cluster wire support");
            ex_.attachRecv(rlo_, rhi_, cap_);
        }
        cudaMemsetAsync(sc_.accum, 0, cell_cap * sizeof(CellSamplingAccumulator), s_);

        if (mpi_.is_root())
            std::fprintf(stderr,
                "[dsmc] capacity = %d particles/rank (%.0f MiB free VRAM, "
                "%zu B/slot, cub temp %.1f MiB)\n",
                cap_, free_b / 1048576.0, per_slot,
                sc_.cub_temp_bytes / 1048576.0);
    }

    void init_particles() {
        if (rings_) {
            fn_ = cfg_.fn > 0 ? cfg_.fn :
                  cfg_.n0 * axis::reference_volume(g_,cfg_.radial_weight) / cfg_.ppc;
            n_ = rings_->fill(cfg_,g_,fn_,cur_,*state_,particle_seed_,s_);
            rings_->setup(cfg_,g_,fn_,s_);
            return;
        }
        // fn may be auto-derived so that ppc and n0 are consistent
        fn_ = (cfg_.fn > 0) ? cfg_.fn
                            : cfg_.n0 * g_.cell_vol / cfg_.ppc;
        n_ = g_.n_cells * cfg_.ppc;
        if (n_ > cap_) {
            if (cluster_) throw std::runtime_error("cluster: insufficient initial particle capacity");
            if (mpi_.is_root())
                std::fprintf(stderr,
                    "[dsmc] WARNING: %d particles > capacity %d, clamping\n",
                    n_, cap_);
            n_ = cap_;
        }
        GasDynamicsGpuSolver<Coll>::init(cur_, n_, cfg_.ppc, g_, cfg_.gas, cfg_.t0,
                              cfg_.v0,
                              cfg_.ic == "tgv" ? cfg_.ic_u0 : 0.0,
                              surf_, particle_seed_, s_, cluster_ && cfg_.gas.n > 1);
        if (cluster_) cluster_->init(cur_, 0, n_, s_);
        cudaStreamSynchronize(s_);
    }

    // ------------------------------------------------------------ pipeline --
    /// Prescribed rigid drift: advance each body's step-start anchor by one
    /// timestep (centre += vel*dt, orientation by omega), then wrap the
    /// centre on fully-periodic axes so periodic images stay consistent.
    /// Called once per step AFTER move/collide — the body state at the end
    /// of a step is what the next step starts from.  Free bodies
    /// (mass > 0) first take the momentum kick: the per-step linear and
    /// angular impulses tallied on device are reduced across ranks and
    /// applied via surf::kick_body, so every rank integrates the same
    /// trajectory (the body table is replicated, not partitioned).
    void advance_bodies() {
        const float dt = static_cast<float>(cfg_.dt);
        // Gas momentum tally: always reduced so the per-body force is
        // available for diagnostics even on prescribed bodies (drag
        // measurement); the kick only applies to free ones (mass > 0).
        if (surf_.n) {
            double h_ft[6 * kMaxBodies] = {};
            cudaMemcpyAsync(h_ft, sc_.body_ft,
                            6 * surf_.n * sizeof(double),
                            cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            MPI_Allreduce(MPI_IN_PLACE, h_ft,
                          6 * surf_.n, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
            for (std::uint8_t b = 0; b < surf_.n; ++b)
                if (surf_.body[b].mass > 0.f)
                    surf::kick_body(surf_.body[b],
                                    h_ft + 6*b, h_ft + 6*b + 3);
            last_body_ft_.assign(h_ft, h_ft + 6 * kMaxBodies);
        }
        auto wrap_body = [this](ImmersedBody& bd) {
            for (int a = 0; a < 3; ++a) {
                if (cfg_.bc_kind[2*a] != BoundaryKind::Periodic ||
                    cfg_.bc_kind[2*a+1] != BoundaryKind::Periodic) continue;
                const float lo = static_cast<float>(cfg_.lo[a]);
                const float L  = static_cast<float>(cfg_.hi[a] - cfg_.lo[a]);
                float c = bd.center[a] - lo;
                c -= std::floor(c / L) * L;          // wrap into [lo, lo+L)
                bd.center[a] = lo + c;
            }
        };
        for (std::uint8_t b = 0; b < surf_.n; ++b) {
            ImmersedBody& bd = surf_.body[b];
            if (!surf::moves(bd)) continue;
            for (int d = 0; d < 3; ++d) bd.center[d] += bd.vel[d] * dt;
            surf::advance_quat(bd, dt);
            wrap_body(bd);
        }
        // ---- round-body contacts (sphere/circle only): pairwise and
        // against physical wall faces.  Fully deterministic on the
        // replicated body table, so every rank converges identically.
        float period[3] = {0.f, 0.f, 0.f};
        for (int a = 0; a < 3; ++a)
            if (cfg_.bc_kind[2*a] == BoundaryKind::Periodic &&
                cfg_.bc_kind[2*a+1] == BoundaryKind::Periodic)
                period[a] = static_cast<float>(cfg_.hi[a] - cfg_.lo[a]);
        for (std::uint8_t i = 0; i < surf_.n; ++i)
            for (std::uint8_t j = i + 1; j < surf_.n; ++j) {
                ImmersedBody& A = surf_.body[i];
                ImmersedBody& B = surf_.body[j];
                if (!surf::round(A) || !surf::round(B)) continue;
                float n[3], depth, xc[3];
                if (surf::contact_pair(A, B, n, depth, xc, period)) {
                    surf::resolve_pair(A, B, n, depth, xc);
                    wrap_body(A);
                    wrap_body(B);
                }
            }
        for (std::uint8_t b = 0; b < surf_.n; ++b) {
            ImmersedBody& bd = surf_.body[b];
            if (!surf::round(bd)) continue;
            for (int f = 0; f < 6; ++f) {
                if (!is_wall(cfg_.bc_kind[f])) continue;
                const int ax = f / 2;
                float n[3], depth, xc[3];
                if (surf::contact_wall(bd, f, static_cast<float>(cfg_.lo[ax]),
                                       static_cast<float>(cfg_.hi[ax]),
                                       n, depth, xc)) {
                    surf::resolve_wall(bd, ax, f & 1,
                                       static_cast<float>(cfg_.lo[ax]),
                                       static_cast<float>(cfg_.hi[ax]),
                                       n, depth, xc);
                    wrap_body(bd);   // a push may re-cross a periodic side
                }
            }
        }
    }

    void emit_inlets() {
        using Ops = GasDynamicsGpuSolver<Coll>;
        const auto& gas = cfg_.gas;
        InletVelocityCdf flux;
        const bool mixture = cluster_ && gas.n > 1;
        if (mixture) flux = {};
        Index cnt[6] = {}, off[6] = {};
        Index total = 0;
        for (std::size_t f = 0; f < 6; ++f) {
            if (!g_.phys_face[f] || kinds_[f] != BoundaryKind::Inlet) continue;
            const int ax = static_cast<int>(faceAxis(f));
            const VReal u_n = (f & 1) ? -bc_params_.vel[f][ax]
                                      :  bc_params_.vel[f][ax];
            const Real rate = inlet_flux_mixture(
                gas, bc_params_.n_in[f], bc_params_.T[f], u_n,
                mixture ? flux.values[f] : nullptr);
            const Real expect = rate * g_.face_area(f) * cfg_.dt / fn_
                                + emit_frac_[f];
            Index k = static_cast<Index>(expect);
            emit_frac_[f] = expect - k;
            if (cluster_ && total + k > cap_ - n_)
                throw std::runtime_error("cluster: inlet capacity exceeded");
            if (total + k > cap_ - n_)
                k = std::max<Index>(cap_ - n_ - total, 0);
            cnt[f] = k; off[f] = total; total += k;
        }
        if (!total) return;
        cudaMemcpyAsync(sc_.emit_cnt, cnt, 6 * sizeof(Index),
                        cudaMemcpyHostToDevice, s_);
        cudaMemcpyAsync(sc_.emit_off, off, 6 * sizeof(Index),
                        cudaMemcpyHostToDevice, s_);
        Ops::emit(cur_, n_, total, sc_.emit_cnt, sc_.emit_off, g_,
                  bc_params_, gas, surf_, cfg_.dt, particle_seed_, step_, s_,
                  mixture ? &flux : nullptr);
        if (cluster_) cluster_->init(cur_, n_, total, s_);
        n_ += total;
    }

    /// Point-particle coupling step (SPARTA fix point/particle port):
    ///   1. k_pp_cellstate  — sampled gas state per cell on device
    ///   2. gather the states of cells holding owned point particles
    ///   3. host: EMA-smooth, integrate ballistically (drag/gravity/BC/
    ///      surf bounce), build the per-cell feedback ledger
    ///   4. k_pp_feedback   — Eq.(14)-(21) momentum/energy onto the gas
    ///   5. host Alltoallv re-ownership migration
    /// dt_eff = every*dt: each coupling step advances the particles over
    /// the whole window with the frozen sampled gas state.
    void sync_pp_to_host() {
        if (!pp_dev_mode_ || !pp_dev_dirty_) return;
        if (pp_n_dev_ > 0) {
            ppsys_.pts.resize(static_cast<std::size_t>(pp_n_dev_));
            cudaMemcpyAsync(ppsys_.pts.data(), sc_.pp_pts,
                            pp_n_dev_ * sizeof(pp::PointParticle),
                            cudaMemcpyDeviceToHost, s_);
        }
        double ddiag[4]{};
        cudaMemcpyAsync(ddiag, sc_.pp_diag, 4 * sizeof(double),
                        cudaMemcpyDeviceToHost, s_);
        cudaStreamSynchronize(s_);
        for (int k = 0; k < 3; ++k) ppsys_.cum_imp[k] = ddiag[k];
        ppsys_.cum_heat = ddiag[3];
        Index nact = 0;
        for (const auto& p : ppsys_.pts)
            if (p.active) ++nact;
        ppsys_.nactive = nact;
        pp_dev_dirty_ = false;
    }

    void pp_step() {
        using Ops = GasDynamicsGpuSolver<Coll>;
        const double dt_eff = cfg_.pp.every * cfg_.dt;
        Ops::pp_cellstate(cur_, sc_, g_, cfg_.gas, fn_, s_);
        if (pp_dev_mode_) {
            const bool use_ema = cfg_.pp.smooth > 1;
            if (use_ema) {
                Ops::pp_ema(sc_, g_.n_cells,
                            2.0 / (cfg_.pp.smooth + 1.0),
                            !pp_ema_seeded_, s_);
                pp_ema_seeded_ = true;
            }
            pp::PointParticleDeviceParameters prm{};
            prm.dt_eff      = dt_eff;
            prm.fnum_s      = cfg_.pp.fnum_s;
            prm.sigma       = cfg_.pp.sigma;
            prm.surf_e      = cfg_.pp.surf_e;
            prm.ema_alpha   = 2.0 / (cfg_.pp.smooth + 1.0);
            for (int d = 0; d < 3; ++d) prm.gravity[d] = cfg_.pp.gravity[d];
            prm.drag        = cfg_.pp.drag;
            prm.heat        = cfg_.pp.heat;
            prm.temperature = cfg_.pp.temperature ? 1 : 0;
            prm.feedback    = cfg_.pp.feedback ? 1 : 0;
            prm.surf        = cfg_.pp.surf ? 1 : 0;
            prm.dem         = 0;
            Ops::pp_step_device(cur_, sc_, pp_n_dev_, g_, kinds_,
                                cfg_.gas, surf_, prm, use_ema, s_);
            pp_dev_dirty_ = true;
            return;
        }
        cudaStreamSynchronize(s_);

        const std::vector<int> cells = ppsys_.needed_cells();
        if (cells.size() > cfg_.pp.max_pp)
            throw std::runtime_error(
                "point_particles: more touched cells than max_pp");
        std::vector<pp::GasCellMoments> states(cells.size());
        if (!cells.empty()) {
            cudaMemcpyAsync(sc_.pp_idx, cells.data(),
                            cells.size() * sizeof(Index),
                            cudaMemcpyHostToDevice, s_);
            Ops::pp_gather(sc_.pp_idx,
                           static_cast<Index>(cells.size()),
                           sc_.pp_cell, sc_.pp_gather, s_);
            cudaMemcpyAsync(states.data(), sc_.pp_gather,
                            cells.size() * sizeof(pp::GasCellMoments),
                            cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
        }

        std::vector<pp::InterphaseDeposit> deps =
            ppsys_.couple(dt_eff, cells, states);
        if (!deps.empty()) {
            cudaMemcpyAsync(sc_.pp_dep, deps.data(),
                            deps.size() * sizeof(pp::InterphaseDeposit),
                            cudaMemcpyHostToDevice, s_);
            Ops::pp_feedback(cur_, sc_, sc_.pp_dep,
                             static_cast<Index>(deps.size()),
                             cfg_.pp.feedback ? cfg_.pp.fnum_s : 0.0,
                             dt_eff, s_);
        }
        ppsys_.migrate();
    }

    /// Isothermal bath (MD-style global peculiar-velocity thermostat):
    ///   1. k_th_state — per-cell bulk u + Bessel-corrected peculiar-
    ///      energy sum S, plus rotational reservoir sums
    ///   2. Allreduce {N,S,ER,ZR} over the whole domain -> one global
    ///      T_tr / T_rot -> one global factor (keeps the spatial
    ///      fluctuation spectrum; a per-cell pin would erase it)
    ///   3. k_th_apply — v = u + lam*(v-u), e_rot/e_vib *= r_int
    /// lam = sqrt(T0/T) for rescale, sqrt(1+dt_eff/tau*(T0/T-1)) for
    /// berendsen; r_int is the linear energy factor T0/T_rot.
    /// Removed heat: translational peculiar KE is S_raw/2 (the Bessel-
    /// corrected S_corr in g[1] is only for the T estimate — using it
    /// here would over-book the removal by ~2*n/(n-1)); the internal
    /// reservoirs take the linear factor, (r_int-1)*ER.
    void thermo_step() {
        using Ops = GasDynamicsGpuSolver<Coll>;
        if (cluster_) cluster_->bath_state(n_, sc_.th_acc, s_, cur_);
        else Ops::th_state(cur_, sc_, g_, cfg_.gas, s_);
        const int nacc = cluster_ && cfg_.gas.n > 1 ? 6 : 5;
        double h[6];
        cudaMemcpyAsync(h, sc_.th_acc, nacc * sizeof(double),
                        cudaMemcpyDeviceToHost, s_);
        cudaStreamSynchronize(s_);
        double g[6];
        MPI_Allreduce(h, g, nacc, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        const double T0 = cfg_.th.T0;
        const double dt_eff = cfg_.th.every * cfg_.dt;
        if (cluster_) {
            if (g[0] < 2) return;
            const double mass = nacc == 6 ? g[5] : g[0];
            cluster::Velocity u{g[1]/mass, g[2]/mass, g[3]/mass};
            double thermal = cfg_.cluster.m1 * (g[4] - mass*u.normSquared());
            if (thermal <= 0) return;
            th_last_T_ = thermal / (3*kBoltzmann*g[0]);
            double w = cfg_.th.type == 1 ? dt_eff/cfg_.th.tau : 1.;
            double lam2 = 1 + w*(T0/th_last_T_ - 1);
            if (lam2 < 0) throw std::runtime_error("cluster: thermostat relaxation time too short");
            cluster_->bath_scale(cur_, n_, u, std::sqrt(lam2), s_);
            th_erm_ += .5*(lam2-1)*thermal*fn_;
            return;
        }
        const double Ttr =
            (g[0] > 0) ? g[1] / (3.0 * g[0] * kBoltzmann) : 0;
        const double Trot =
            (g[3] > 0) ? 2.0 * g[2] / (g[3] * kBoltzmann) : 0;
        double lam = 1.0, r_int = 1.0;
        if (Ttr > 0) {
            const double w = (cfg_.th.type == 1)
                ? dt_eff / cfg_.th.tau : 1.0;
            lam = std::sqrt(1.0 + w * (T0 / Ttr - 1.0));
        }
        if (Trot > 0) {
            const double w = (cfg_.th.type == 1)
                ? dt_eff / cfg_.th.tau : 1.0;
            r_int = 1.0 + w * (T0 / Trot - 1.0);
        }
        Ops::th_apply(cur_, n_, sc_, lam, r_int, s_);
        th_erm_ += 0.5 * (lam * lam - 1.0) * g[4] * fn_
                   + (r_int - 1.0) * g[2] * fn_;
        th_last_T_ = Ttr;
    }

    /// Physical-space velocity forcing (mode-sum, constant energetics):
    ///   1. host: OU-diffuse the wave-table phases, upload (a few KB)
    ///   2. k_force_kick — per particle F(x) = sum e cos(k.x+phi),
    ///      block-reduce {M, Q=sum m v.F, R=sum m F^2} with the pre-kick
    ///      velocity, then v += A_prev*dt_eff*F
    ///   3. Allreduce -> exact injected energy for the bookkeeping,
    ///      and next-step amplitude via the constant-energetics
    ///      quadratic A*Q + (dt/2)R*A^2 = eps*M (Bassenne 2016).
    /// A is applied one step after its Q,R were measured — a lag of one
    /// coupling step, so the injection converges to eps on average
    /// rather than exactly per step (the variance is O(dt)).
    void force_step() {
        using Ops = GasDynamicsGpuSolver<Coll>;
        // tripping schedule: outside [t0,t1) nothing happens and the
        // lagged amplitude resets so the field cannot linger
        const double env = fc::envelope(step_, cfg_.fc.t0, cfg_.fc.t1,
                                        cfg_.fc.ramp);
        if (env <= 0.0) { fc_A_ = 0.0; return; }
        const double dt_eff = cfg_.fc.every * cfg_.dt;
        fc::ou_advance(fc_modes_, dt_eff, cfg_.fc.tau, fc_rng_);
        cudaMemcpyAsync(sc_.fc_modes, fc_modes_.data(),
                        fc_modes_.size() * sizeof(fc::Mode),
                        cudaMemcpyHostToDevice, s_);
        Ops::force_kick(cur_, n_, sc_, cfg_.gas,
                        static_cast<Index>(fc_modes_.size()),
                        static_cast<float>(fc_A_ * dt_eff), s_);
        double h[4];
        cudaMemcpyAsync(h, sc_.fc_acc, 4 * sizeof(double),
                        cudaMemcpyDeviceToHost, s_);
        cudaStreamSynchronize(s_);
        double g[4];
        MPI_Allreduce(h, g, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        // real injected energy this step (bookkeeping uses THIS step's
        // measured Q,R, so it is exact regardless of A's lag)
        fc_ein_ += (fc_A_ * dt_eff * g[1]
                    + 0.5 * fc_A_ * fc_A_ * dt_eff * dt_eff * g[2]) * fn_;
        fc_Q_ = g[1];
        fc_A_ = cfg_.fc.amax > 0
            ? std::min(fc::solve_A(g[1], g[2], g[0],
                                   cfg_.fc.eps * env, dt_eff),
                       cfg_.fc.amax)
            : fc::solve_A(g[1], g[2], g[0], cfg_.fc.eps * env, dt_eff);
    }

    void migrate() {
        using Ops = GasDynamicsGpuSolver<Coll>;
        for (std::size_t d = 0; d < (rings_ ? 1 : 3); ++d) {
            // sequential per-axis pass: particles sent in axis d-1 are
            // flagged and skipped here — a corner-crosser hops via two
            // ranks instead of being duplicated to both neighbours.
            Ops::mark_axis(cur_, n_, g_, static_cast<int>(d), cap_, sc_, s_);
            Index cnt[2];
            cudaMemcpyAsync(cnt, sc_.send_cnt + 2 * d, 2 * sizeof(Index),
                            cudaMemcpyDeviceToHost, s_);
            cudaStreamSynchronize(s_);
            const Index nlo = cnt[0], nhi = cnt[1];

            for (int side = 0; side < 2; ++side) {
                auto idx = sc_.send_idx + (2*d + side) * cap_;
                auto buf = side ? sc_.sbuf_hi : sc_.sbuf_lo;
                if (state_) state_->pack(cur_, idx, buf, cnt[side], g_, d, side, s_);
                else Ops::pack_migrants(cur_, idx, buf, cnt[side], g_, d, side, s_);
            }
            cudaStreamSynchronize(s_);
            migrated_ += static_cast<Index>(nlo + nhi);

            AxisExchangeResult r;
            if (nb_[d][0] == mpi_.rank() && nb_[d][1] == mpi_.rank()) {
                // undecomposed periodic axis: fold locally, no exchange
                r.low = sc_.sbuf_lo; r.lowCount = nlo;
                r.high = sc_.sbuf_hi; r.highCount = nhi;
            } else {
                r = ex_.exchangeAxis(static_cast<int>(d),
                                      sc_.sbuf_lo, nlo, sc_.sbuf_hi, nhi);
                ex_.sync();
            }
            if (state_ && n_ + r.lowCount + r.highCount > cap_) {
                // Reclaim departing slots before appending a large inflow.
                n_ = state_->compact(cur_, alt_, n_, sc_.perm, sc_.perm_s, s_);
                std::swap(cur_, alt_);
                if (n_ + r.lowCount + r.highCount > cap_)
                    throw std::runtime_error("FP64 migrant capacity exceeded");
            }
            if (n_ + r.lowCount + r.highCount > cap_) {
                overflow_ += (n_ + r.lowCount + r.highCount) - cap_;
                r.lowCount = r.highCount = 0;      // drop (reported in diagnostics)
            }
            if (state_) {
                state_->append(cur_, n_, r.low, r.lowCount, s_);
                state_->append(cur_, n_ + r.lowCount, r.high, r.highCount, s_);
            } else Ops::append_raw(cur_, n_, r.low, r.lowCount, r.high, r.highCount, s_);
            n_ += r.lowCount + r.highCount;
        }
        n_ = state_ ? state_->compact(cur_, alt_, n_, sc_.perm, sc_.perm_s, s_)
                      : Ops::compact(cur_, alt_, n_, sc_, s_);
        std::swap(cur_, alt_);
    }

    /// Re-home particles until a full x/y/z pass sends nothing anywhere —
    /// a repartition can leave a migrant beyond its first-hop neighbour
    /// when the receiving slab is narrower than the slab it shed (chain
    /// transfer), so the per-axis exchange repeats to a fixed point.
    /// Flag bits prevent double-sends; each call compacts in between.
    void migrate_settled() {
        bool settled = false;
        for (int hop = 0; hop < mpi_.size(); ++hop) {
            const Count before = migrated_;
            migrate();
            if (mpi_.allreduce_sum(migrated_ - before) == 0) {
                settled = true;
                break;
            }
        }
        // Any stragglers are clamped into the boundary cell next step and
        // re-attempted by the regular migrate() — warn so a pathological
        // case stays visible instead of silently polluting one frame.
        if (!settled && mpi_.is_root())
            std::fprintf(stderr,
                "[dsmc] WARNING: balance re-homing did not settle in %d "
                "hops\n", mpi_.size());
    }

    /// Dynamic load balancing (Phase A — non-uniform product cuts):
    ///   1. device per-axis slab weights (this step's cell_cnt histogram
    ///      + leaf_w per active cell) -> host -> world Allreduce
    ///      (disjoint union of owned cells, so a plain SUM is exact)
    ///   2. exact imbalance I = w_max/w_mean over the same weight model
    ///      (n_ + leaf_w * n_active — no device work needed)
    ///   3. deterministic greedy cuts per axis, identical on all ranks
    ///   4. apply: new i0/n_local/bounds -> reset cell-resident state
    ///      (accum + nsamp restart, sigcrmax transient bounded by the 4N
    ///      collide clamp; flow_frac/AMR rebuilt) -> pp tables re-seated
    ///   5. re-home particles through the ordinary migration path
    /// The product topology is preserved — every face keeps exactly one
    /// neighbour, so exchange routes and mark/pack kernels are unchanged.
    void balance_tick() {
        using Ops = GasDynamicsGpuSolver<Coll>;
        bal_next_ = step_ + cfg_.bal.every;          // schedule next tick
        const auto t0 = clk::now();
        const Index nc = active_cells();
        const float extra = static_cast<float>(cfg_.bal.leaf_w);

        cudaMemsetAsync(sc_.bal_w, 0,
                        bal_w_n_ * sizeof(double), s_);
        Ops::axis_weights(sc_, g_, extra, sc_.bal_w + bal_off_[0],
                          sc_.bal_w + bal_off_[1],
                          sc_.bal_w + bal_off_[2], s_, rings_ ? rings_->roots : nullptr, nc);
        std::vector<double> w(static_cast<std::size_t>(bal_w_n_));
        cudaMemcpyAsync(w.data(), sc_.bal_w,
                        bal_w_n_ * sizeof(double), cudaMemcpyDeviceToHost, s_);
        cudaStreamSynchronize(s_);
        MPI_Allreduce(MPI_IN_PLACE, w.data(), bal_w_n_, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);

        // measured imbalance (same weight model as the axis sums)
        const double wl = static_cast<double>(n_) + extra * nc;
        double wmax = wl, wsum = wl;
        MPI_Allreduce(MPI_IN_PLACE, &wmax, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &wsum, 1, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
        bal_Ilast_ = wmax / (wsum / mpi_.size());

        // new per-axis cuts — identical on every rank (same reduced
        // weights, same deterministic greedy, same per-slab caps)
        std::array<std::vector<Index>,3> ncut;
        bool changed = false;
        for (std::size_t d = 0; d < 3; ++d) {
            ncut[d] = partition_axis(w.data() + bal_off_[d], g_.n_global[d],
                                     bal_caps_[d].data(),
                                     dims_[d]);
            if (ncut[d].empty()) return;         // infeasible caps -> keep
            if (ncut[d] != cuts_[d]) changed = true;
        }
        if (bal_Ilast_ <= cfg_.bal.thresh || !changed) return;

        for (std::size_t d = 0; d < 3; ++d) cuts_[d] = std::move(ncut[d]);
        apply_bounds();

        // cell-resident state restart (accum is post-output already, this
        // additionally clears sigcrmax — a bounded transient over-sample)
        cudaMemsetAsync(sc_.accum, 0, cell_cap_ * sizeof(CellSamplingAccumulator), s_);
        nsamp_ = 0;
        if (cluster_) cluster_->reset(cell_cap_, s_);
        if (rings_) rings_->setup(cfg_,g_,fn_,s_);
        if (cfg_.amr.on) {
            Ops::amr_init(sc_, g_, surf_, amr_prm_.is_2d != 0, s_);
            for (int l = 0; l < cfg_.amr.max_level; ++l)
                if (!Ops::amr_adapt(sc_, g_, cfg_.gas, surf_, amr_prm_, fn_,
                                    0, s_))
                    break;
        } else if (!rings_) {
            Ops::flow_frac(sc_.flow_frac, g_, surf_, s_);
        }
        pp_ema_seeded_ = false;
        if (ppsys_.cfg.on) ppsys_.update_partition(g_, cuts_);

        migrate_settled();

        if (mpi_.is_root()) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  clk::now() - t0).count();
            auto join = [](const std::vector<Index>& v, std::string& s) {
                for (std::size_t i = 0; i < v.size(); ++i) {
                    if (i) s += ',';
                    s += std::to_string(v[i]);
                }
            };
            std::string cx, cy, cz;
            join(cuts_[0], cx); join(cuts_[1], cy); join(cuts_[2], cz);
            std::fprintf(stderr,
                "[dsmc] balance @%d: I=%.2f -> repartitioned (%.1f ms)\n"
                "[dsmc]   cuts x={%s} y={%s} z={%s}\n",
                step_, bal_Ilast_, ms, cx.c_str(), cy.c_str(), cz.c_str());
        }
    }

    void diagnostics() {
        double h[7];
        if (cluster_) {
            cluster::diagnose(*cluster_, sc_.cell_off, active_cells(), fn_, h, mpi_.is_root(), s_, rings_.get(), cur_);
        } else if (rings_) {
            axis::sample(cur_, state_->cur, sc_.cell_off, rings_->cells, cfg_.gas,
                         rings_->buf.instant, false, s_);
            rings_->diagnose(g_,cfg_.gas,h,s_);
        } else GasDynamicsGpuSolver<Coll>::diagnostics(cur_, n_, sc_, h, s_);
        cudaStreamSynchronize(s_);
        double gsum[7];
        MPI_Allreduce(h, gsum, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        // collective: must be called on EVERY rank (never inside is_root)
        const Count migrated_tot =
            mpi_.allreduce_sum(static_cast<Count>(migrated_));
        // per-rank load imbalance I = w_max/w_mean — same weight model the
        // balancer partitions (particles + leaf_w per active cell)
        double bal_I = 0.0;
        if (cfg_.bal.on) {
            const Index nac = active_cells();
            const double wl = static_cast<double>(n_) +
                              cfg_.bal.leaf_w * nac;
            double mx = wl, sm = wl;
            MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &sm, 1, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
            bal_I = mx / (sm / mpi_.size());
        }
        const Real m = cluster_ ? cfg_.cluster.m1 : cfg_.gas.mass_avg, fn = fn_;
        const Real KE = gsum[4] * m * fn;
        const Real ER = gsum[5] * fn, EV = gsum[6] * fn;
        if (mpi_.is_root()) {
            if (rings_)
                std::fprintf(stderr, "[axisymmetric] rank0 simulators=%d fn=%.12g radial_weight=%d\n",
                             n_, fn_, int(cfg_.radial_weight));
            const double inv = 1.0 / cfg_.diag_every;
            std::fprintf(stderr,
                "[dsmc] step %4d | N=%.4e  mom=(%.3e %.3e %.3e)  "
                "E=%.4e J  migrated=%lld  dropped=%d\n"
                "[dsmc]   ms/step: emit=%.1f move=%.1f mig=%.1f "
                "sort=%.1f coll=%.1f samp=%.1f\n",
                step_, gsum[0] * fn,
                gsum[1] * m * fn, gsum[2] * m * fn, gsum[3] * m * fn,
                KE + ER + EV,
                static_cast<long long>(migrated_tot),
                overflow_,
                phase_ms_[0]*inv, phase_ms_[1]*inv, phase_ms_[2]*inv,
                phase_ms_[3]*inv, phase_ms_[4]*inv, phase_ms_[5]*inv);
            for (std::uint8_t b = 0; b < surf_.n; ++b) {
                if (last_body_ft_.empty()) break;
                const double* ft = last_body_ft_.data() + 6*b;
                const ImmersedBody& bd = surf_.body[b];
                std::fprintf(stderr,
                    "[dsmc]   body%u  F=(%.4e %.4e %.4e) N  "
                    "T=(%.3e %.3e %.3e) N m  c=(%.4f %.4f %.4f)  "
                    "v=(%.2e %.2e %.2e)%s\n",
                    b, ft[0]/cfg_.dt, ft[1]/cfg_.dt, ft[2]/cfg_.dt,
                    ft[3]/cfg_.dt, ft[4]/cfg_.dt, ft[5]/cfg_.dt,
                    bd.center[0], bd.center[1], bd.center[2],
                    bd.vel[0], bd.vel[1], bd.vel[2],
                    bd.mass > 0.f ? "  (free)" : "");
            }
        }
        if (ppsys_.cfg.on) {
            sync_pp_to_host();
            ppsys_.print_diag(stderr);
        }
        if (cfg_.th.on && mpi_.is_root()) {
            // bath power over the window = dissipation rate at stationarity
            const double dE = th_erm_ - th_erm_pv_;
            std::fprintf(stderr,
                "[dsmc]   thermo: Ttr=%.2f K  E_rm=%.4e J  "
                "P_th=%.4e W\n",
                th_last_T_, th_erm_,
                dE / (cfg_.diag_every * cfg_.dt));
            th_erm_pv_ = th_erm_;
        }
        if (cfg_.fc.on && mpi_.is_root()) {
            const double dE = fc_ein_ - fc_ein_pv_;
            std::fprintf(stderr,
                "[dsmc]   forcing: A=%.3e m/s^2  E_in=%.4e J  "
                "P_in=%.4e W  Q=%.4e\n",
                fc_A_, fc_ein_,
                dE / (cfg_.diag_every * cfg_.dt), fc_Q_);
            fc_ein_pv_ = fc_ein_;
        }
        if (cfg_.amr.on && mpi_.is_root()) {
            std::fprintf(stderr,
                "[dsmc]   amr: leaves=%d / %d (root=%d)\n",
                sc_.amr_n_leaves, sc_.amr_max_cells, g_.n_cells);
        }
        if (cfg_.bal.on && mpi_.is_root())
            std::fprintf(stderr,
                "[dsmc]   load: I=%.2f (thresh=%.2f)\n",
                bal_I, cfg_.bal.thresh);
        overflow_ = 0; migrated_ = 0;
        phase_ms_.fill(0.0);
    }

    void sample_clusters() {
        cluster_->measure(sc_.cell_off, active_cells(), true, s_, rings_ ? rings_->dimers : nullptr, cur_);
        if (cluster_->csd)
            cluster_->sample_csd(cfg_.csd_stations, cur_, n_, g_, cfg_.axisymmetric,
                                 cfg_.radial_weight, s_);
    }

    void write_output() {
        if (cluster_) {
            if (!nsamp_) {
                sample_clusters();
                ++nsamp_;
            }
            cluster::output(*cluster_, sc_.flow_frac, g_, cfg_, step_, fn_,
                            nsamp_, step_ - cluster_last_, s_, rings_.get());
            cluster_last_ = step_;
            nsamp_ = 0;
            return;
        }
        if (rings_) {
            if (!nsamp_) {
                axis::sample(cur_, state_->cur, sc_.cell_off, rings_->cells, cfg_.gas,
                             rings_->buf.sum, false, s_);
                ++nsamp_;
            }
            rings_->output(cfg_,g_,step_,nsamp_,sc_.accum,s_);
            nsamp_ = 0;
            return;
        }
        using Ops = GasDynamicsGpuSolver<Coll>;
        if (nsamp_ == 0) nsamp_ = 1;
        const Index nsamp_cur = nsamp_;
        const Index n_amr = (cfg_.amr.on && sc_.amr_n_leaves > 0)
                            ? sc_.amr_n_leaves : 0;
        std::vector<OctreeLeaf>   h_leaves;
        std::vector<CellSamplingAccumulator> h_lacc;
        std::vector<float>     h_lff;
        if (n_amr > 0) {
            h_leaves.resize(static_cast<std::size_t>(n_amr));
            h_lacc.resize(static_cast<std::size_t>(n_amr));
            h_lff.resize(static_cast<std::size_t>(n_amr));
            cudaMemcpyAsync(h_leaves.data(), sc_.amr_leaves,
                            n_amr * sizeof(OctreeLeaf),
                            cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_lacc.data(), sc_.accum,
                            n_amr * sizeof(CellSamplingAccumulator),
                            cudaMemcpyDeviceToHost, s_);
            cudaMemcpyAsync(h_lff.data(), sc_.flow_frac,
                            n_amr * sizeof(float),
                            cudaMemcpyDeviceToHost, s_);
        }
        if (cfg_.amr.on && sc_.amr_n_leaves > 0)
            Ops::amr_macro_to_root(sc_, fields_dev_, g_, fn_, cfg_.gas,
                                   nsamp_, s_);
        else
            Ops::macro(sc_.accum, fields_dev_, g_.n_cells, fn_, g_.cell_vol,
                       cfg_.gas, nsamp_, sc_.flow_frac, s_);
        nsamp_ = 0;
        cudaStreamSynchronize(s_);

        // fields -> host (kFieldCount per cell)
        const Index nc = g_.n_cells;
        hbuf_.resize(macroscopicFieldCount * static_cast<std::size_t>(nc));
        cudaMemcpy(hbuf_.data(), fields_dev_,
                   macroscopicFieldCount * nc * sizeof(Real), cudaMemcpyDeviceToHost);

        // de-interleave into per-field contiguous slabs (ranges view over
        // the interleaved buffer: F[k*nc+c] = hbuf_[kFieldCount*c + slot[k]])
        static const char* names[5] = {"number_density", "temperature_tr",
                                       "temperature_rot", "temperature_vib",
                                       "collisions"};
        constexpr int slot[5] = {0, 1, 5, 6, 7};
        std::vector<MacroscopicFieldView> fields;
        for (int k = 0; k < 5; ++k) {
            hfields_[k].resize(nc);
            for (Index c = 0; c < nc; ++c)
                hfields_[k][c] = hbuf_[macroscopicFieldCount * c + slot[k]];
            fields.push_back({names[k], hfields_[k].data()});
        }
        hvel_.resize(3 * static_cast<std::size_t>(nc));
        for (Index c = 0; c < nc; ++c)
            for (int j = 0; j < 3; ++j)
                hvel_[3 * c + j] = hbuf_[macroscopicFieldCount * c + 2 + j];

        write_step(MPI_COMM_WORLD, cfg_.output_prefix, step_,
                   step_ * cfg_.dt,
                   gdims_, goff_, ldims_, g_.glo, g_.dx,
                   fields, hvel_.data());

        if (n_amr > 0) {
            const hsize_t nl = static_cast<hsize_t>(n_amr);
            std::vector<float>  lo_v(3 * nl), dx_v(3 * nl);
            std::vector<int>    lvl_v(nl);
            std::vector<double> nd_v(nl, 0.0), tt_v(nl, 0.0),
                                vel_v(3 * nl, 0.0);
            {
                const double mass = cfg_.gas.mass_avg;
                for (hsize_t i = 0; i < nl; ++i) {
                    for (int d = 0; d < 3; ++d) {
                        lo_v[3*i + d] = h_leaves[i].lo[d];
                        dx_v[3*i + d] = h_leaves[i].dx[d];
                    }
                    lvl_v[i] = h_leaves[i].level;
                    const CellSamplingAccumulator& a = h_lacc[i];
                    const double nb = a.n / static_cast<double>(nsamp_cur);
                    const int sh = (amr_prm_.is_2d ? 2 : 3) *
                                   static_cast<int>(h_leaves[i].level);
                    const float vscale = 1.0f / static_cast<float>(1u << sh);
                    const double ff = (nb >= 1e-9)
                        ? static_cast<double>(std::max(h_lff[i], vscale / 64.f))
                        : static_cast<double>(h_lff[i]);
                    const double veff = g_.cell_vol * ff;
                    if (nb >= 1e-9 && veff > 0.0) {
                        nd_v[i] = nb * fn_ / veff;
                        const double ux = a.vsum[0] / a.n;
                        const double uy = a.vsum[1] / a.n;
                        const double uz = a.vsum[2] / a.n;
                        const double u2 = ux*ux + uy*uy + uz*uz;
                        tt_v[i] = mass * (a.v2sum / a.n - u2) /
                                  (3.0 * kBoltzmann);
                        vel_v[3*i + 0] = ux;
                        vel_v[3*i + 1] = uy;
                        vel_v[3*i + 2] = uz;
                    }
                }
            }
            auto write_amr = [&](hid_t f) {
                auto wr2_f32 = [&](const char* nm, const std::vector<float>& v) {
                    hsize_t dm[2] = {nl, 3};
                    hid_t sp = H5Screate_simple(2, dm, nullptr);
                    hid_t ds = H5Dcreate2(f, nm, H5T_NATIVE_FLOAT, sp,
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL,
                             H5P_DEFAULT, v.data());
                    H5Dclose(ds); H5Sclose(sp);
                };
                auto wr1_i32 = [&](const char* nm, const std::vector<int>& v) {
                    hsize_t dm[1] = {nl};
                    hid_t sp = H5Screate_simple(1, dm, nullptr);
                    hid_t ds = H5Dcreate2(f, nm, H5T_NATIVE_INT, sp,
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    H5Dwrite(ds, H5T_NATIVE_INT, H5S_ALL, H5S_ALL,
                             H5P_DEFAULT, v.data());
                    H5Dclose(ds); H5Sclose(sp);
                };
                auto wr1_f64 = [&](const char* nm, const std::vector<double>& v) {
                    hsize_t dm[1] = {nl};
                    hid_t sp = H5Screate_simple(1, dm, nullptr);
                    hid_t ds = H5Dcreate2(f, nm, H5T_NATIVE_DOUBLE, sp,
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                             H5P_DEFAULT, v.data());
                    H5Dclose(ds); H5Sclose(sp);
                };
                auto wr2_f64 = [&](const char* nm, const std::vector<double>& v) {
                    hsize_t dm[2] = {nl, 3};
                    hid_t sp = H5Screate_simple(2, dm, nullptr);
                    hid_t ds = H5Dcreate2(f, nm, H5T_NATIVE_DOUBLE, sp,
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                             H5P_DEFAULT, v.data());
                    H5Dclose(ds); H5Sclose(sp);
                };
                wr2_f32("amr_lo",             lo_v);
                wr2_f32("amr_dx",             dx_v);
                wr1_i32("amr_level",          lvl_v);
                wr1_f64("amr_number_density", nd_v);
                wr1_f64("amr_temperature_tr", tt_v);
                wr2_f64("amr_velocity",       vel_v);
            };
            if (mpi_.size() == 1) {
                if (mpi_.is_root()) {
                    const std::string h5file =
                        fmt::format("{}_{:06d}.h5", cfg_.output_prefix, step_);
                    hid_t f = H5Fopen(h5file.c_str(), H5F_ACC_RDWR,
                                      H5P_DEFAULT);
                    if (f >= 0) { write_amr(f); H5Fclose(f); }
                }
            } else {
                // multi-rank: each rank serially dumps its own leaves +
                // owning slab descriptor (no collectives involved)
                const std::string pf =
                    fmt::format("{}_rank{}_{:06d}.h5", cfg_.output_prefix,
                                mpi_.rank(), step_);
                hid_t f = H5Fcreate(pf.c_str(), H5F_ACC_TRUNC,
                                    H5P_DEFAULT, H5P_DEFAULT);
                if (f >= 0) {
                    write_amr(f);
                    hsize_t one = 1;
                    hid_t sp = H5Screate_simple(1, &one, nullptr);
                    int rk = mpi_.rank();
                    hid_t ds = H5Dcreate2(f, "amr_rank", H5T_NATIVE_INT, sp,
                                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    H5Dwrite(ds, H5T_NATIVE_INT, H5S_ALL, H5S_ALL,
                             H5P_DEFAULT, &rk);
                    H5Dclose(ds); H5Sclose(sp);
                    hsize_t six = 6;
                    sp = H5Screate_simple(1, &six, nullptr);
                    int slab[6] = {g_.i0[0], g_.i0[1], g_.i0[2],
                                   g_.n_local[0], g_.n_local[1], g_.n_local[2]};
                    ds = H5Dcreate2(f, "amr_slab", H5T_NATIVE_INT, sp,
                                    H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                    H5Dwrite(ds, H5T_NATIVE_INT, H5S_ALL, H5S_ALL,
                             H5P_DEFAULT, slab);
                    H5Dclose(ds); H5Sclose(sp);
                    H5Fclose(f);
                }
            }
        }
    }

    // ------------------------------------------------------------------ data
    const SimulationConfig& cfg_;
    MpiRuntime&       mpi_;
    MPI_Comm      cart_;
    Ex&           ex_;
    cudaStream_t  s_ = nullptr;

    CartesianBlock        g_{};
    std::array<std::array<int,2>,3> nb_{};
    std::array<BoundaryKind,6>   kinds_{};
    BoundaryParameters    bc_params_{};
    Real        emit_frac_[6] = {};
    /// Owning device copies of an Stl body's mesh/SDF/CSR arrays.
    struct StlDevice {
        float* sdf = nullptr;
        int*   vox_off = nullptr;
        int*   vox_tris = nullptr;
        float* tris = nullptr;
        StlDevice() = default;
        StlDevice(const StlDevice&) = delete;
        StlDevice& operator=(const StlDevice&) = delete;
        StlDevice(StlDevice&& o) noexcept
            : sdf(o.sdf), vox_off(o.vox_off), vox_tris(o.vox_tris),
              tris(o.tris) {
            o.sdf = o.tris = nullptr;
            o.vox_off = o.vox_tris = nullptr;
        }
        ~StlDevice() { cudaFree(sdf); cudaFree(vox_off);
                       cudaFree(vox_tris); cudaFree(tris); }
    };

    SurfTable   surf_{};     ///< body state; center/quat = step-start anchor
    std::vector<StlDevice> stl_dev_;   ///< Stl mesh device arrays

    /// Owning device copies of a body's conduction mesh + temperature
    /// field (see surf/cond_mesh.hpp).  `q` is the nodal deposition
    /// ledger tallied by k_move inside a coupling window.
    struct CondDevice {
        float*  nodes     = nullptr;
        int*    bfaces    = nullptr;
        int*    fvox_off  = nullptr;
        int*    fvox_list = nullptr;
        float*  T         = nullptr;    ///< nodal temperature field
        double* q         = nullptr;    ///< nodal energy ledger [J]
        CondDevice() = default;
        CondDevice(const CondDevice&) = delete;
        CondDevice& operator=(const CondDevice&) = delete;
        CondDevice(CondDevice&& o) noexcept
            : nodes(o.nodes), bfaces(o.bfaces), fvox_off(o.fvox_off),
              fvox_list(o.fvox_list), T(o.T), q(o.q) {
            o.nodes = nullptr; o.bfaces = nullptr;
            o.fvox_off = o.fvox_list = nullptr;
            o.T = nullptr; o.q = nullptr;
        }
        ~CondDevice() { cudaFree(nodes); cudaFree(bfaces);
                        cudaFree(fvox_off); cudaFree(fvox_list);
                        cudaFree(T); cudaFree(q); }
    };
    std::vector<CondDevice> cond_dev_;
    /// host mirror of each conduction field (double for the FEM solve);
    /// index = Config::cond index, shared by the bodies referencing it
    std::vector<std::vector<double>> cond_host_T_;
    int cond_every_ = 0;     ///< conduction window [steps], 0 = off

    std::unique_ptr<DeviceMemoryPool> arena_;
    std::unique_ptr<axis::AxisymmetricDomain> rings_;
    std::unique_ptr<cluster::ClusterSimulationState> state_; // FP64 transport (axisymmetric or cluster)
    cluster::ClusterSimulationState* cluster_ = nullptr;     // non-owning, chemistry only
    int cluster_last_ = 0;
    std::uint64_t particle_seed_ = 0;
    SimulationParticle*   p_[2] = {nullptr, nullptr};
    SimulationParticle*   cur_ = nullptr;     ///< live particle array
    SimulationParticle*   alt_ = nullptr;     ///< idle buffer (compact/sort target)
    SimulationParticle*   rlo_ = nullptr;     // recv buffers owned by the exchanger
    SimulationParticle*   rhi_ = nullptr;
    Real*       fields_dev_ = nullptr;
    SimulationDeviceBuffers sc_{};

    Index cap_ = 0, n_ = 0;
    Real  fn_  = 0;
    std::vector<double> last_body_ft_;   ///< last step's reduced {F·dt,T·dt}
    Index nsamp_ = 0;
    int   step_ = 0;
    Index overflow_ = 0;
    Index migrated_ = 0;
    using clk = std::chrono::steady_clock;
    std::array<double, 6> phase_ms_{};
    clk::time_point lap_t_{};

    std::vector<Real> hbuf_, hvel_;
    std::array<std::vector<Real>,5> hfields_;
    std::array<Index,3> gdims_{}, goff_{}, ldims_{};

    // --- load balancing (Phase A: non-uniform product cuts) ---
    std::array<int,3>          dims_{}, coords_{};   ///< cart decomposition
    std::array<std::vector<Index>,3> cuts_{};        ///< per-axis cell cuts
    std::array<std::vector<Index>,3> bal_caps_{};    ///< per-slab cap [cells]
    std::array<Index,3>        ncap_{};              ///< this rank's caps
    Index n_cells_cap_ = 0;    ///< max local root cells (allocation bound)
    Index cell_cap_    = 0;    ///< allocated accum/flow_frac entries
    int   bal_next_    = 0;    ///< next step balance_tick may fire
    double bal_Ilast_  = 1.0;  ///< imbalance factor at last tick
    int   bal_off_[3]  = {};   ///< axis offsets into sc_.bal_w
    int   bal_w_n_     = 0;    ///< nx+ny+nz when balance is on

    // --- point-particle coupling (host-side system + ofstream sink) ---
    pp::PointParticleSystem        ppsys_{};
    std::ofstream  pp_traj_;
    bool           pp_dev_mode_   = false;
    bool           pp_dev_dirty_  = false;
    bool           pp_ema_seeded_ = false;
    Index          pp_n_dev_      = 0;

    // --- isothermal bath bookkeeping ---
    double th_erm_    = 0.0;   ///< cumulative removed heat [J]
    double th_erm_pv_ = 0.0;   ///< value at previous diagnostics print
    double th_last_T_ = 0.0;   ///< last measured global T_tr [K]

    // --- mode-sum forcing state ---
    std::vector<fc::Mode> fc_modes_;   ///< wave table (replicated, seeded)
    std::mt19937_64       fc_rng_;     ///< OU phase-diffusion stream
    double fc_A_    = 0.0;  ///< current kick amplitude [m/s^2]
    double fc_ein_  = 0.0;  ///< cumulative injected energy [J]
    double fc_ein_pv_ = 0.0;
    double fc_Q_    = 0.0;  ///< last measured sum m v.F

    // --- GPU-native AMR parameters ---
    AdaptiveMeshParameters amr_prm_{};
};

} // namespace dsmc
