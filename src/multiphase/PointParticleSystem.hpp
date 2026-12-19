// pp/point_particle.hpp — host-side point-particle coupling system.
//
// Port of SPARTA `fix point/particle` + `dump point_particle_hdf5`
// (Shin et al. 2024 two-phase mean-field coupling + LSD DEM contacts) to
// our sorted-particle DSMC architecture:
//
//   * point particles are a small host-side population partitioned by
//     cell owner (they are NOT geometric bodies — gas never collides
//     with them; coupling is through correlations + feedback)
//   * every `every` steps the solver runs k_pp_cellstate on device,
//     gathers the states of cells containing owned particles here, then
//     couple() computes DEM soft-sphere contact forces/torques (with a
//     persistent Verlet neighbor list, tangential spring history, Coulomb
//     friction, and MPI halo ghost exchange) and integrates particles
//     ballistically over dt_eff = every*dt under gravity + drag (Singh et
//     al. 2022 correlation or a Cd(speed-ratio) table) + heat transfer
//     (GSS analytic correlation or a St(speed-ratio) table) + DEM forces
//   * per-cell ledgers (force on gas, work/heat into the solid) go back
//     to device and k_pp_feedback applies the Eq.(14)–(21) update:
//     bulk shift du, peculiar-velocity rescale phi, erot rescale
//
// Ownership/migration uses the regular block decomposition (owner is
// computed analytically, exchange is a host Alltoallv — particle counts
// are small, so device residency is not worth it).
#pragma once

#include <mpi.h>
#include <hdf5.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include "io/TextFormatting.hpp"
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "numerics/PrecisionTypes.hpp"
#include "mesh/CartesianBlock.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "kinetics/GasSpecies.hpp"
#include "geometry/ImmersedBody.hpp"
#include "geometry/TriangulatedSurface.hpp"
#include "multiphase/PointParticleState.hpp"

namespace dsmc::pp {

/// YAML knobs for `point_particles:`.
struct PointParticleConfig {
    bool        on          = false;
    std::string file;                  ///< particle list (see load())
    int         every       = 1;       ///< coupling cadence [steps]
    bool        feedback    = true;    ///< two-way momentum/energy feedback
    int         drag        = 1;       ///< 1 = Singh analytic, 0 = Cd table
    std::string drag_table;            ///< speed-ratio -> Cd lookup file
    bool        temperature = false;   ///< evolve particle T via Q_conv
    int         heat        = 1;       ///< 1 = GSS analytic, 0 = St table
    std::string heat_table;            ///< speed-ratio -> St lookup file
    bool        dem         = false;   ///< DEM soft-sphere contacts
    double      kn          = 0.0;     ///< normal spring stiffness [N/m]
    double      kt          = 0.0;     ///< tangential stiffness [N/m]
    double      gn          = 0.0;     ///< normal damping [kg/s]
    double      gt          = 0.0;     ///< tangential damping [kg/s]
    double      mu          = 0.0;     ///< Coulomb friction coeff
    double      fnum_s      = 1.0;     ///< real grains per point particle
    double      gravity[3]{};
    int         smooth      = 1;       ///< EMA window on cell state
    double      sigma       = 1.0;     ///< thermal accommodation coeff
    bool        surf        = true;    ///< specular bounce off bodies
    double      surf_e      = 1.0;     ///< restitution for surf bounces
    Index       max_pp      = 65536;   ///< device staging capacity
    std::string traj;                  ///< CSV trajectory dump (root only)
    int         traj_every  = 0;       ///< CSV dump cadence (0 = off)
    std::string h5_prefix;             ///< HDF5+XDMF dump prefix (empty=off)
    int         h5_every    = 0;       ///< HDF5 dump cadence (0 = off)
};

/// 1-D lookup table (speed ratio -> Cd or St).
struct InterpolationTable1D {
    std::vector<double> x, y;
    void load(const std::string& path, const char* what) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error(
            std::string("point_particles: cannot open ") + what +
            " table '" + path + "'");
        double a, b;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (std::sscanf(line.c_str(), "%lf %lf", &a, &b) == 2) {
                x.push_back(a); y.push_back(b);
            }
        }
        if (x.size() < 2) throw std::runtime_error(
            "point_particles: lookup table needs >= 2 rows");
        for (std::size_t i = 1; i < x.size(); ++i)
            if (x[i] <= x[i-1]) throw std::runtime_error(
                "point_particles: table x must be increasing");
    }
    double at(double s) const {
        if (s <= x.front()) return y.front();
        if (s >= x.back())  return y.back();
        std::size_t lo = 0, hi = x.size() - 1;
        while (hi - lo > 1) {
            const std::size_t m = (lo + hi) / 2;
            (x[m] <= s ? lo : hi) = m;
        }
        return y[lo] + (y[hi] - y[lo]) * (s - x[lo]) / (x[hi] - x[lo]);
    }
};

/// Persistent DEM neighbor (Verlet) list entry with inline tangential history.
struct ContactNeighborPair {
    int    id_lo = 0, id_hi = 0;
    double delta_t[3]{};
};

/// The host coupling system.  Owns this rank's share of the particle
/// population; positions/velocities are replicated nowhere — each rank
/// owns exactly the particles whose cell lies in its block.
class PointParticleSystem {
public:
    PointParticleConfig              cfg{};
    std::vector<PointParticle> pts;
    // decomposition description (filled by init)
    double  glo[3]{}, ghi[3]{}, dx[3]{};
    Index   nglob[3]{}, nloc[3]{}, i0[3]{};
    int     dims[3]{};
    /// Per-axis global cell boundaries (uniform until a load-balance
    /// repartition moves them); cuts_[d][c] = first global cell index of
    /// the rank at Cartesian coordinate c along axis d, size dims[d]+1.
    std::array<std::vector<Index>,3> cuts_{};
    std::array<BoundaryKind,6> bc{};
    MPI_Comm cart = MPI_COMM_WORLD;
    int     rank = 0, nranks = 1;
    const SurfTable*                  surf   = nullptr;
    const std::vector<surf::TriangulatedSurface>* meshes = nullptr;
    // species data cached for the Singh drag & GSS heat closures
    const GasMixture* gas = nullptr;
    double sp_muref[maxSpeciesCount]{};
    // diagnostics (global sums, real units)
    double  cum_imp[3]{};             ///< applied interphase impulse [N s]
    double  cum_heat = 0.0;           ///< applied thermal/rot transfer [J]
    Index   nactive = 0;

    /// Re-seat the decomposition after a dynamic load-balance repartition:
    /// replaces the cut tables + local extents, clears the cell-indexed
    /// caches (sizes change with n_local), and re-maps owned particles'
    /// icell.  Particles now outside the block get icell = -1 — they are
    /// skipped by needed_cells()/couple() until migrate() re-homes them.
    void update_partition(const CartesianBlock& g,
                          const std::array<std::vector<Index>,3>& cuts) {
        for (int d = 0; d < 3; ++d) {
            i0[d]   = g.i0[d];
            nloc[d] = g.n_local[d];
            cuts_[d] = cuts[d];
        }
        n_cells_local_ = nloc[0] * nloc[1] * nloc[2];
        cell_slot_.assign(static_cast<std::size_t>(n_cells_local_), -1);
        dep_slot_.assign(static_cast<std::size_t>(n_cells_local_), -1);
        cell_seen_.assign(static_cast<std::size_t>(n_cells_local_), 0);
        touched_cells_.clear();
        if (cfg.smooth > 1) {
            ema_vec_.assign(static_cast<std::size_t>(n_cells_local_),
                            GasCellMoments{});
            ema_seeded_.assign(static_cast<std::size_t>(n_cells_local_), 0);
        }
        dem_nb_valid_ = false;
        for (auto& p : pts) {
            if (!p.active) continue;
            Index gix[3]; cell_triple(p.x, gix);
            if (owner_of(gix) != rank) { p.icell = -1; continue; }
            Index lc[3];
            for (int d = 0; d < 3; ++d) lc[d] = gix[d] - i0[d];
            p.icell = static_cast<int>(
                lc[0] + nloc[0] * (lc[1] + nloc[1] * lc[2]));
        }
    }

private:
    InterpolationTable1D drag_tbl_;
    InterpolationTable1D heat_tbl_;
    double  ema_alpha_ = 1.0;
    Index   n_cells_local_ = 0;
    // Flat O(1) cell-indexed tables (allocated once in init(), zero heap
    // churn or hash-map lookups in the coupling hot path):
    std::vector<int>          cell_slot_;     // [n_cells_local] cell -> states idx (-1 = none)
    std::vector<GasCellMoments>    ema_vec_;       // [n_cells_local] EMA state per cell
    std::vector<std::uint8_t> ema_seeded_;    // [n_cells_local] 0/1 seeded flag
    std::vector<int>          dep_slot_;      // [n_cells_local] cell -> dep_out_ idx (-1 = none)
    std::vector<InterphaseDeposit>      dep_out_;       // reused output vector for couple()
    mutable std::vector<std::uint8_t> cell_seen_;
    mutable std::vector<int>          touched_cells_;

    // ---- DEM contact state & persistent Verlet neighbor list ----
    struct ContactKey {
        int id_lo = 0, id_hi = 0;
        bool operator==(const ContactKey& o) const {
            return id_lo == o.id_lo && id_hi == o.id_hi;
        }
    };
    struct ContactKeyHash {
        std::size_t operator()(const ContactKey& k) const {
            const std::size_t h1 = static_cast<unsigned int>(k.id_lo);
            const std::size_t h2 = static_cast<unsigned int>(k.id_hi);
            return (h1 << 32) ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };
    struct WallContactKey {
        int id = 0, face = 0;
        bool operator==(const WallContactKey& o) const {
            return id == o.id && face == o.face;
        }
    };
    struct WallContactKeyHash {
        std::size_t operator()(const WallContactKey& k) const {
            const std::size_t h1 = static_cast<unsigned int>(k.id);
            const std::size_t h2 = static_cast<unsigned int>(k.face);
            return (h1 << 8) ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };
    struct ContactHistory {
        double       delta_t[3]{};
        std::int64_t last_step = -1;
    };
    struct ContactHistoryUpdate {
        int          id_lo = 0, id_hi = 0;
        double       delta_t[3]{};
        std::int64_t last_step = -1;
    };
    struct DemGhost {
        int    id = 0, owner = 0;
        double x[3]{}, v[3]{}, omega[3]{};
        double radius = 0.0, mass = 0.0;
    };
    struct BinEntry {
        int kind  = 0;   // 0 = local pts index, 1 = ghost_buf index
        int index = 0;
    };

    std::unordered_map<ContactKey, ContactHistory, ContactKeyHash> pp_hist_;
    std::unordered_map<WallContactKey, ContactHistory, WallContactKeyHash> wall_hist_;
    std::vector<ContactNeighborPair> dem_pairs_;
    std::vector<int>       dem_pairs_off_;
    std::vector<double>    dem_xbuild_;
    std::vector<int>       dem_id2idx_;
    // Persistent flat CSR bin storage for DEM spatial hashing (zero inner vector allocs)
    std::vector<int>       bin_cnt_;
    std::vector<int>       bin_off_;
    std::vector<int>       bin_cursor_;
    std::vector<BinEntry>  bin_entries_;
    int                    dem_nb_maxid_ = 0;
    int                    dem_nb_np_    = 0;
    bool                   dem_nb_valid_ = false;
    std::int64_t           dem_seq_      = 0;

    // --------------------------------------------------------- helpers --

    static void cross3(const double a[3], const double b[3], double c[3]) {
        c[0] = a[1]*b[2] - a[2]*b[1];
        c[1] = a[2]*b[0] - a[0]*b[2];
        c[2] = a[0]*b[1] - a[1]*b[0];
    }
    static double norm3(const double v[3]) {
        return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    }
    static void update_tangential_history(double delta_t[3],
                                          const double n[3],
                                          const double vt[3],
                                          double dt) {
        const double dot = delta_t[0]*n[0] + delta_t[1]*n[1] + delta_t[2]*n[2];
        delta_t[0] = (delta_t[0] - dot*n[0]) + vt[0]*dt;
        delta_t[1] = (delta_t[1] - dot*n[1]) + vt[1]*dt;
        delta_t[2] = (delta_t[2] - dot*n[2]) + vt[2]*dt;
    }

    bool is_periodic_axis(int d) const {
        return bc[2*d] == BoundaryKind::Periodic && bc[2*d+1] == BoundaryKind::Periodic;
    }

    /// Owner rank of the global cell triple (block decomposition).
    /// Uses the per-axis cut tables — identical results on every rank
    /// since the tables are computed deterministically from Allreduce'd
    /// weights.
    int owner_of(const Index gix[3]) const {
        int cd[3];
        for (int d = 0; d < 3; ++d) {
            const auto& ct = cuts_[d];
            if (ct.size() < 2) {           // tables not seeded yet: uniform
                const Index base = nglob[d] / dims[d];
                const Index rem  = nglob[d] % dims[d];
                const Index thr  = rem * (base + 1);
                cd[d] = (gix[d] < thr)
                    ? static_cast<int>(gix[d] / (base + 1))
                    : static_cast<int>(rem + (gix[d] - thr) / base);
                continue;
            }
            // c with ct[c] <= gix < ct[c+1]
            const auto it = std::upper_bound(ct.begin() + 1, ct.end(),
                                             gix[d]);
            cd[d] = static_cast<int>(it - ct.begin()) - 1;
            cd[d] = std::clamp(cd[d], 0, dims[d] - 1);
        }
        int r = 0;
        MPI_Cart_rank(cart, cd, &r);
        return r;
    }

    /// Global cell triple of a position (clamped inside the domain).
    void cell_triple(const double x[3], Index gix[3]) const {
        for (int d = 0; d < 3; ++d) {
            double s = (x[d] - glo[d]) / dx[d];
            Index i = static_cast<Index>(std::floor(s));
            if (i < 0) i = 0;
            if (i >= nglob[d]) i = nglob[d] - 1;
            gix[d] = i;
        }
    }

    /// Wrap onto the global domain on periodic axes.  Returns false when
    /// the point lies outside a non-periodic face.
    bool wrap(double x[3]) const {
        for (int d = 0; d < 3; ++d) {
            if (x[d] >= glo[d] && x[d] < ghi[d]) continue;
            if (!is_periodic_axis(d)) return false;
            const double L = ghi[d] - glo[d];
            x[d] -= std::floor((x[d] - glo[d]) / L) * L;
        }
        return true;
    }

    /// Level set at a world point for body b, host side (the body's SDF
    /// pointer is device memory after upload — Stl is evaluated through
    /// the host mesh instead).
    float level_host(const ImmersedBody& b, const double x[3]) const {
        const float xf[3] = {static_cast<float>(x[0]),
                             static_cast<float>(x[1]),
                             static_cast<float>(x[2])};
        float l[3];
        surf::to_local(b, xf, l);
        if (static_cast<SurfaceShape>(b.shape) == SurfaceShape::Stl)
            return (*meshes)[b.mesh].level(l);
        return l[0]*l[0]*b.inv_axes2[0] + l[1]*l[1]*b.inv_axes2[1] +
               l[2]*l[2]*b.inv_axes2[2] - 1.f;
    }

    void normal_host(const ImmersedBody& b, const double x[3],
                     double n[3]) const {
        const double h = 1e-7;
        double m = 0.0;
        for (int d = 0; d < 3; ++d) {
            double xp[3] = {x[0], x[1], x[2]};
            double xm[3] = {x[0], x[1], x[2]};
            xp[d] += h; xm[d] -= h;
            n[d] = (level_host(b, xp) - level_host(b, xm)) / (2.0 * h);
            m += n[d] * n[d];
        }
        m = std::sqrt(m);
        if (m > 0) for (int d = 0; d < 3; ++d) n[d] /= m;
        else { n[0] = 1; n[1] = n[2] = 0; }
    }

    /// Singh et al. 2022 drag coefficient — continuum Cd bridged against
    /// the exact free-molecular value by the rarefaction parameter Br.
    /// Direct port of SPARTA fix_point_particle::singh_drag_coeff.
    double singh_cd(const GasCellMoments& gs, double vr, double dp,
                    double tp) const {
        const double T = gs.temp, gamma = gs.gamma_mix, w = gs.wmix;
        if (vr <= 0 || gs.mu <= 0 || T <= 0 || gamma <= 1) return 0;
        const double mach = vr / std::sqrt(gamma * gs.rsp * T);
        const double re   = gs.rho * vr * dp / gs.mu;
        if (mach <= 0 || re <= 0) return 0;
        const double knd = gs.lambda > 0 ? gs.lambda / dp : 1e30;
        const double s = mach * std::sqrt(0.5 * gamma), s2 = s * s;
        const double cdfm =
            (2*s2 + 1) * std::exp(-s2) / (std::sqrt(M_PI) * s2 * s)
            + (4*s2*s2 + 4*s2 - 1) * std::erf(s) / (2 * s2 * s2)
            + (2 * cfg.sigma / (3 * s)) * std::sqrt(M_PI * tp / T);
        const double gexp = gamma / (gamma - 1);
        const double wexp = (gamma + 1 - 2*w*(gamma - 1)) / (2 * gamma);
        const double wrt_base = std::pow(mach, 2*w) / re;
        const double fknden = 1 + knd*(2.514 + 0.8*std::exp(-0.55/knd));
        double ccd, wrt;
        if (mach <= 1) {
            const double th = std::pow(1 + 0.5*(gamma - 1)*mach*mach, gexp);
            const double ree = re * std::pow(th, wexp);
            const double bl = 1 + 9.4 / std::sqrt(ree);
            ccd = 0.272 * th * bl * bl;
            wrt = wrt_base * std::pow(1 + tp/T, w);
        } else {
            const double ma2 = mach*mach;
            const double mpk2 = ((gamma - 1)*ma2 + 2) /
                                (2*gamma*ma2 - (gamma - 1));
            const double tpk = T * (((gamma - 1)*ma2 + 2) *
                                    (2*gamma*ma2 - (gamma - 1))) /
                               ((gamma + 1)*(gamma + 1)*ma2);
            const double upk = (2 + (gamma - 1)*ma2) / ((gamma + 1)*ma2);
            const double thpk = std::pow(1 + 0.5*(gamma - 1)*mpk2, gexp);
            const double beta = 1 / (0.356*mach + 0.644);
            const double reepk = re * std::pow(T/(beta*beta*tpk), w) *
                                 std::pow(thpk, wexp);
            const double bl = 1 + 9.4 / std::sqrt(reepk);
            const double c1 =
                (0.9 - 0.272*std::pow(1 + (gamma - 1)*(gamma - 1) /
                                          (4*gamma), gexp)) /
                (1 - (gamma - 1) / ((gamma + 1)*0.356*mach));
            ccd = c1*(1 - beta*upk) + 0.272*thpk*bl*bl;
            wrt = wrt_base * std::pow(1 + tp/tpk, w);
        }
        const double br = wrt * (1 + std::pow(mach, 1 - 2*w));
        const double fkn = 1 / (fknden * (1 + 1.27*wrt));
        const double br18 = std::pow(br, 1.8);
        return ccd*fkn/(1 + br18) + cdfm*br18/(1 + br18);
    }

    /// GSS gas-solid heat-transfer rate [W] into a grain of diameter dp
    /// at temperature tp (Shin et al. 2024 App. C; Gallis FM + Ozawa/
    /// Whitaker/Huang continuum + Sherman harmonic interpolation).
    /// Direct port of SPARTA fix_point_particle::gss_heat_rate.
    double gss_heat_rate(const GasCellMoments& gs, double vr, double dp,
                         double tp) const {
        const double T = gs.temp;
        if (T <= 0.0 || gs.kappa <= 0.0 || gs.mu <= 0.0 || !gas) return 0.0;

        const double gamma = gs.gamma_mix;
        const double mach = (gamma > 1.0)
            ? vr / std::sqrt(gamma * gs.rsp * T) : 0.0;
        const double tr = T * (1.0 + std::sqrt(gs.prandtl) * 0.5 *
                                     (gamma - 1.0) * mach * mach);

        double nu = 2.0;
        if (vr > 0.0) {
            const double re = gs.rho * vr * dp / gs.mu;
            const double pr13 = std::pow(gs.prandtl, 1.0 / 3.0);
            nu = 2.0 * (1.0 + 0.17 * std::pow(re, 0.2) * pr13) +
                 0.24 * std::pow(re, 0.7) * pr13;
        }
        const double qcm = M_PI * dp * gs.kappa * (tr - tp) * nu;

        const double ap  = 0.25 * M_PI * dp * dp;
        const double ttr = tp / T;
        const double lim = 2.0 / std::sqrt(M_PI);
        double qfm = 0.0;
        for (int k = 0; k < gas->n; ++k) {
            const double nkk = gs.nrho[k];
            if (nkk <= 0.0) continue;
            const double mk   = gas->sp[k].mass;
            const double c0sq = 2.0 * kBoltzmann * T / mk;
            const double sk   = vr / std::sqrt(c0sq);
            const double sk2  = sk * sk;
            double k1, k2;
            if (sk > 1.0e-8) {
                const double erfs = std::erf(sk);
                const double serf = 2.0 * sk / std::sqrt(M_PI) * std::exp(-sk2);
                k1 = ((3.0 + 12.0*sk2 + 4.0*sk2*sk2)*erfs +
                      (5.0 + 2.0*sk2)*serf) / (8.0 * sk);
                k2 = ((4.0 + 8.0*sk2)*erfs + 4.0*serf) / (8.0 * sk);
            } else {
                k1 = k2 = lim;
            }
            const double lamk = gas->sp[k].zeta_rot;
            qfm += cfg.sigma * mk * nkk * std::pow(c0sq, 1.5) * ap *
                   (k1 - ttr*k2 + 0.25*lamk*(1.0 - ttr)*k2);
        }
        if (qfm * qcm <= 0.0) return 0.0;
        return qfm * qcm / (qfm + qcm);
    }

public:
    /// Compute DEM soft-sphere contact forces and torques (particle-particle
    /// and particle-wall) over coupling step `dt_eff`.
    /// Direct port of SPARTA fix_point_particle::compute_dem_contact_forces.
    void compute_dem_forces(double dt_eff) {
        const int np = static_cast<int>(pts.size());
        for (int i = 0; i < np; ++i) {
            for (int d = 0; d < 3; ++d) {
                pts[i].demf[d]      = 0.0;
                pts[i].demtorque[d] = 0.0;
            }
        }
        if (!cfg.dem || cfg.kn <= 0.0 || dt_eff <= 0.0) return;
        const std::int64_t cur_step = ++dem_seq_;
        const double tiny = 1.0e-20;

        double max_r = 0.0;
        for (const auto& p : pts)
            if (p.active && p.radius > max_r) max_r = p.radius;
        double max_r_glob = 0.0;
        MPI_Allreduce(&max_r, &max_r_glob, 1, MPI_DOUBLE, MPI_MAX, cart);
        if (max_r_glob <= 0.0) return;
        const double halo = 2.0 * max_r_glob;

        double proc_box[6] = {
            glo[0] + i0[0]*dx[0], glo[0] + (i0[0]+nloc[0])*dx[0],
            glo[1] + i0[1]*dx[1], glo[1] + (i0[1]+nloc[1])*dx[1],
            glo[2] + i0[2]*dx[2], glo[2] + (i0[2]+nloc[2])*dx[2]
        };
        std::vector<DemGhost> ghost_buf;

        if (nranks > 1) {
            std::vector<double> proc_boxes(6 * nranks, 0.0);
            MPI_Allgather(proc_box, 6, MPI_DOUBLE,
                          proc_boxes.data(), 6, MPI_DOUBLE, cart);

            const double prd[3] = {ghi[0]-glo[0], ghi[1]-glo[1], ghi[2]-glo[2]};
            std::vector<int> scnt(nranks, 0), rcnt(nranks, 0);
            std::vector<std::vector<DemGhost>> slist(nranks);

            for (const auto& p : pts) {
                if (!p.active) continue;
                for (int proc = 0; proc < nranks; ++proc) {
                    if (proc == rank) continue;
                    const double* pbox = &proc_boxes[6 * proc];
                    double shifted[3] = {p.x[0], p.x[1], p.x[2]};
                    for (int d = 0; d < 3; ++d) {
                        if (!is_periodic_axis(d)) continue;
                        const double ctr = 0.5 * (pbox[2*d] + pbox[2*d+1]);
                        const double del = shifted[d] - ctr;
                        if (del > 0.5*prd[d])       shifted[d] -= prd[d];
                        else if (del < -0.5*prd[d]) shifted[d] += prd[d];
                    }
                    bool near = true;
                    for (int d = 0; d < 3; ++d) {
                        if (nglob[d] == 1 && is_periodic_axis(d)) continue;
                        if (shifted[d] < pbox[2*d] - halo ||
                            shifted[d] > pbox[2*d+1] + halo) {
                            near = false; break;
                        }
                    }
                    if (!near) continue;
                    DemGhost g{};
                    g.id = p.id; g.owner = rank;
                    g.radius = p.radius; g.mass = p.mass;
                    for (int d = 0; d < 3; ++d) {
                        g.x[d] = shifted[d];
                        g.v[d] = p.v[d];
                        g.omega[d] = p.omega[d];
                    }
                    slist[proc].push_back(g);
                    ++scnt[proc];
                }
            }
            MPI_Alltoall(scnt.data(), 1, MPI_INT, rcnt.data(), 1, MPI_INT, cart);
            int stot = 0, rtot = 0;
            std::vector<int> sdisp(nranks, 0), rdisp(nranks, 0);
            for (int r = 0; r < nranks; ++r) {
                sdisp[r] = stot; rdisp[r] = rtot;
                stot += scnt[r]; rtot += rcnt[r];
            }
            std::vector<DemGhost> sbuf(stot);
            for (int r = 0; r < nranks; ++r)
                std::copy(slist[r].begin(), slist[r].end(),
                          sbuf.begin() + sdisp[r]);
            ghost_buf.resize(rtot);
            const int gsz = static_cast<int>(sizeof(DemGhost));
            std::vector<int> sb(nranks), rb(nranks), sd(nranks), rd(nranks);
            for (int r = 0; r < nranks; ++r) {
                sb[r] = scnt[r]*gsz; rb[r] = rcnt[r]*gsz;
                sd[r] = sdisp[r]*gsz; rd[r] = rdisp[r]*gsz;
            }
            MPI_Alltoallv(stot ? sbuf.data() : nullptr,
                          sb.data(), sd.data(), MPI_BYTE,
                          rtot ? ghost_buf.data() : nullptr,
                          rb.data(), rd.data(), MPI_BYTE, cart);
        } else {
            proc_box[0] = proc_box[2] = proc_box[4] =  1.0e300;
            proc_box[1] = proc_box[3] = proc_box[5] = -1.0e300;
            for (const auto& p : pts) {
                if (!p.active) continue;
                for (int d = 0; d < 3; ++d) {
                    if (p.x[d] < proc_box[2*d])   proc_box[2*d]   = p.x[d];
                    if (p.x[d] > proc_box[2*d+1]) proc_box[2*d+1] = p.x[d];
                }
            }
            if (proc_box[0] > proc_box[1]) {
                for (int d = 0; d < 3; ++d) {
                    proc_box[2*d]   = glo[d];
                    proc_box[2*d+1] = ghi[d];
                }
            }
        }

        // ---- Verlet neighbor-list bookkeeping ----
        int maxid = 0;
        for (const auto& p : pts)
            if (p.active && p.id > maxid) maxid = p.id;
        const bool dense_ids = maxid >= 0 && maxid <= 8 * np + 16;

        bool nb_rebuild = !dem_nb_valid_ || !dense_ids ||
                          np != dem_nb_np_ || maxid > dem_nb_maxid_;
        const double skin = 2.0 * max_r_glob;
        const double trigger2 = 0.25 * skin * skin;
        if (!nb_rebuild) {
            for (const auto& p : pts) {
                if (!p.active) continue;
                const double* xb = &dem_xbuild_[3 * p.id];
                const double dx0 = p.x[0]-xb[0], dy0 = p.x[1]-xb[1],
                             dz0 = p.x[2]-xb[2];
                if (dx0*dx0 + dy0*dy0 + dz0*dz0 > trigger2) {
                    nb_rebuild = true; break;
                }
            }
        }

        const bool need_bins = nb_rebuild || nranks > 1 || !dense_ids;
        const double blo[3] = {proc_box[0]-halo, proc_box[2]-halo, proc_box[4]-halo};
        const double bhi[3] = {proc_box[1]+halo, proc_box[3]+halo, proc_box[5]+halo};
        // binsize = 2*halo = 4*max_r >= r_i + r_j + skin, so candidate pairs
        // are guaranteed to lie within a 3x3x3 (+/-1) bin neighbourhood
        // instead of 5x5x5 (+/-2) — 4.6x fewer bin visits.
        const double binsize = (2.0 * halo > 1.0e-12) ? (2.0 * halo) : 1.0e-12;
        const bool is2d = (nglob[2] == 1 && is_periodic_axis(2));
        int nbx = std::max(1, static_cast<int>((bhi[0]-blo[0])/binsize) + 1);
        int nby = std::max(1, static_cast<int>((bhi[1]-blo[1])/binsize) + 1);
        int nbz = is2d ? 1 : std::max(1, static_cast<int>((bhi[2]-blo[2])/binsize) + 1);
        const std::size_t nbins = static_cast<std::size_t>(nbx) * nby * nbz;

        auto bin_coords = [&](const double x[3], int& ix, int& iy, int& iz) {
            ix = std::clamp(static_cast<int>((x[0]-blo[0])/binsize), 0, nbx-1);
            iy = std::clamp(static_cast<int>((x[1]-blo[1])/binsize), 0, nby-1);
            iz = is2d ? 0 : std::clamp(static_cast<int>((x[2]-blo[2])/binsize), 0, nbz-1);
        };
        if (need_bins) {
            bin_cnt_.assign(nbins, 0);
            for (int i = 0; i < np; ++i) {
                if (!pts[i].active) continue;
                int ix, iy, iz; bin_coords(pts[i].x, ix, iy, iz);
                ++bin_cnt_[(iz*nby + iy)*nbx + ix];
            }
            for (int i = 0; i < static_cast<int>(ghost_buf.size()); ++i) {
                int ix, iy, iz; bin_coords(ghost_buf[i].x, ix, iy, iz);
                ++bin_cnt_[(iz*nby + iy)*nbx + ix];
            }
            bin_off_.resize(nbins + 1);
            bin_off_[0] = 0;
            for (std::size_t b = 0; b < nbins; ++b)
                bin_off_[b + 1] = bin_off_[b] + bin_cnt_[b];
            bin_cursor_.assign(bin_off_.begin(), bin_off_.begin() + nbins);
            bin_entries_.resize(static_cast<std::size_t>(bin_off_[nbins]));
            for (int i = 0; i < np; ++i) {
                if (!pts[i].active) continue;
                int ix, iy, iz; bin_coords(pts[i].x, ix, iy, iz);
                const int b = (iz*nby + iy)*nbx + ix;
                bin_entries_[bin_cursor_[b]++] = BinEntry{0, i};
            }
            for (int i = 0; i < static_cast<int>(ghost_buf.size()); ++i) {
                int ix, iy, iz; bin_coords(ghost_buf[i].x, ix, iy, iz);
                const int b = (iz*nby + iy)*nbx + ix;
                bin_entries_[bin_cursor_[b]++] = BinEntry{1, i};
            }
        }

        if (nb_rebuild) {
            std::vector<ContactNeighborPair> old_pairs;
            old_pairs.swap(dem_pairs_);
            if (dense_ids) {
                std::vector<unsigned long long> keys;
                for (int i = 0; i < np; ++i) {
                    const PointParticle& pi = pts[i];
                    if (!pi.active) continue;
                    int ix, iy, iz; bin_coords(pi.x, ix, iy, iz);
                    for (int kk = std::max(0, iz-1); kk <= std::min(nbz-1, iz+1); ++kk)
                      for (int jj = std::max(0, iy-1); jj <= std::min(nby-1, iy+1); ++jj)
                        for (int ii = std::max(0, ix-1); ii <= std::min(nbx-1, ix+1); ++ii) {
                            const int b = (kk*nby + jj)*nbx + ii;
                            for (int m = bin_off_[b]; m < bin_off_[b + 1]; ++m) {
                                const BinEntry& entry = bin_entries_[m];
                                if (entry.kind != 0 || entry.index <= i) continue;
                                const PointParticle& pj = pts[entry.index];
                                if (!pj.active) continue;
                                const double rsum = pi.radius + pj.radius + skin;
                                const double dx0 = pj.x[0]-pi.x[0],
                                             dy0 = pj.x[1]-pi.x[1],
                                             dz0 = pj.x[2]-pi.x[2];
                                if (dx0*dx0 + dy0*dy0 + dz0*dz0 >= rsum*rsum) continue;
                                const int id_lo = std::min(pi.id, pj.id);
                                const int id_hi = std::max(pi.id, pj.id);
                                keys.push_back(
                                    (static_cast<unsigned long long>(
                                         static_cast<unsigned int>(id_lo)) << 32) |
                                    static_cast<unsigned int>(id_hi));
                            }
                        }
                }
                std::sort(keys.begin(), keys.end());
                keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

                // Both `old_pairs` and `keys` are strictly sorted by packed
                // (id_lo, id_hi) key — merge linearly in O(N) with zero hash-map
                // allocation.
                auto pack_key = [](int lo, int hi) -> unsigned long long {
                    return (static_cast<unsigned long long>(
                                static_cast<unsigned int>(lo)) << 32) |
                           static_cast<unsigned int>(hi);
                };
                std::size_t old_i = 0;
                const std::size_t n_old = old_pairs.size();

                dem_pairs_.assign(keys.size(), ContactNeighborPair{});
                dem_pairs_off_.assign(maxid + 2, 0);
                for (std::size_t k = 0; k < keys.size(); ++k) {
                    const unsigned long long target = keys[k];
                    ContactNeighborPair& pr = dem_pairs_[k];
                    pr.id_lo = static_cast<int>(target >> 32);
                    pr.id_hi = static_cast<int>(target & 0xffffffffULL);
                    while (old_i < n_old &&
                           pack_key(old_pairs[old_i].id_lo, old_pairs[old_i].id_hi) < target)
                        ++old_i;
                    if (old_i < n_old &&
                        pack_key(old_pairs[old_i].id_lo, old_pairs[old_i].id_hi) == target) {
                        const ContactNeighborPair& old = old_pairs[old_i];
                        for (int d = 0; d < 3; ++d) pr.delta_t[d] = old.delta_t[d];
                    }
                    dem_pairs_off_[pr.id_lo + 1]++;
                }
                for (int id = 0; id <= maxid; ++id)
                    dem_pairs_off_[id + 1] += dem_pairs_off_[id];

                dem_xbuild_.assign(3 * (maxid + 1), 0.0);
                for (const auto& p : pts)
                    if (p.active)
                        for (int d = 0; d < 3; ++d)
                            dem_xbuild_[3 * p.id + d] = p.x[d];
                dem_nb_maxid_ = maxid;
                dem_nb_np_    = np;
                dem_nb_valid_ = true;
            } else {
                dem_nb_valid_ = false;
            }
        }

        if (dense_ids) {
            dem_id2idx_.assign(maxid + 1, -1);
            for (int i = 0; i < np; ++i)
                if (pts[i].active) dem_id2idx_[pts[i].id] = i;
        }
        const bool use_nb = dense_ids && dem_nb_valid_;

        std::vector<int> hist_scnt(nranks, 0);
        std::vector<std::vector<ContactHistoryUpdate>> hist_slist(nranks);

        auto do_pair = [&](int i, bool remote_pair, int jloc,
                           int id_j, int owner_j,
                           const double* xj, const double* vj, const double* wj,
                           double rj, double m_j, double* nb_delta) {
            PointParticle& pi = pts[i];
            const bool i_is_lo = (pi.id < id_j);
            const int id_lo = i_is_lo ? pi.id : id_j;
            const int id_hi = i_is_lo ? id_j  : pi.id;
            const double* x_lo = i_is_lo ? pi.x     : xj;
            const double* x_hi = i_is_lo ? xj       : pi.x;
            const double* v_lo = i_is_lo ? pi.v     : vj;
            const double* v_hi = i_is_lo ? vj       : pi.v;
            const double* w_lo = i_is_lo ? pi.omega : wj;
            const double* w_hi = i_is_lo ? wj       : pi.omega;
            const double  r_lo = i_is_lo ? pi.radius : rj;
            const double  r_hi = i_is_lo ? rj        : pi.radius;
            const double  m_lo = i_is_lo ? pi.mass   : m_j;
            const double  m_hi = i_is_lo ? m_j       : pi.mass;
            const double  m_eff = m_lo * m_hi / (m_lo + m_hi + 1.0e-300);

            const double sep[3] = {x_hi[0]-x_lo[0], x_hi[1]-x_lo[1], x_hi[2]-x_lo[2]};
            const double rsum = r_lo + r_hi;
            const double r2 = sep[0]*sep[0] + sep[1]*sep[1] + sep[2]*sep[2];
            if (r2 >= rsum * rsum) {
                if (nb_delta) nb_delta[0] = nb_delta[1] = nb_delta[2] = 0.0;
                return;
            }

            double nvec[3] = {1.0, 0.0, 0.0};
            const double dist = std::sqrt(r2);
            if (dist > tiny) {
                const double inv = 1.0 / dist;
                for (int d = 0; d < 3; ++d) nvec[d] = sep[d] * inv;
            } else {
                const double vr_fb[3] = {v_hi[0]-v_lo[0], v_hi[1]-v_lo[1], v_hi[2]-v_lo[2]};
                const double vr2 = vr_fb[0]*vr_fb[0] + vr_fb[1]*vr_fb[1] + vr_fb[2]*vr_fb[2];
                if (vr2 > tiny) {
                    const double inv = 1.0 / std::sqrt(vr2);
                    for (int d = 0; d < 3; ++d) nvec[d] = vr_fb[d] * inv;
                }
            }

            const double overlap = rsum - dist;
            if (overlap <= 0.0) {
                if (nb_delta) nb_delta[0] = nb_delta[1] = nb_delta[2] = 0.0;
                return;
            }

            const double rlo_c[3] = { r_lo*nvec[0],  r_lo*nvec[1],  r_lo*nvec[2]};
            const double rhi_c[3] = {-r_hi*nvec[0], -r_hi*nvec[1], -r_hi*nvec[2]};
            double wcr[3];
            cross3(w_lo, rlo_c, wcr);
            const double vclo[3] = {v_lo[0]+wcr[0], v_lo[1]+wcr[1], v_lo[2]+wcr[2]};
            cross3(w_hi, rhi_c, wcr);
            const double vchi[3] = {v_hi[0]+wcr[0], v_hi[1]+wcr[1], v_hi[2]+wcr[2]};

            const double vrel[3] = {vchi[0]-vclo[0], vchi[1]-vclo[1], vchi[2]-vclo[2]};
            const double vn = vrel[0]*nvec[0] + vrel[1]*nvec[1] + vrel[2]*nvec[2];
            const double damp_cap = m_eff / dt_eff;
            const double gn_eff = std::min(cfg.gn, damp_cap);
            const double gt_eff = std::min(cfg.gt, damp_cap);
            const double fn = cfg.kn * overlap - gn_eff * vn;
            if (fn <= 0.0) {
                if (nb_delta) nb_delta[0] = nb_delta[1] = nb_delta[2] = 0.0;
                return;
            }

            const double vt[3] = {
                vrel[0] - vn*nvec[0],
                vrel[1] - vn*nvec[1],
                vrel[2] - vn*nvec[2]
            };

            ContactKey key{id_lo, id_hi};
            double delta_t[3]{};
            if (nb_delta) {
                for (int d = 0; d < 3; ++d) delta_t[d] = nb_delta[d];
            } else if (auto it = pp_hist_.find(key); it != pp_hist_.end()) {
                for (int d = 0; d < 3; ++d) delta_t[d] = it->second.delta_t[d];
            }
            update_tangential_history(delta_t, nvec, vt, dt_eff);

            double ft_hi[3]{};
            if (cfg.kt > 0.0 || cfg.gt > 0.0) {
                for (int d = 0; d < 3; ++d)
                    ft_hi[d] = -cfg.kt * delta_t[d] - gt_eff * vt[d];
                if (cfg.mu > 0.0) {
                    const double ftmag = norm3(ft_hi);
                    const double ftmax = cfg.mu * fn;
                    if (ftmag > ftmax && ftmag > tiny) {
                        const double scale = ftmax / ftmag;
                        for (int d = 0; d < 3; ++d) ft_hi[d] *= scale;
                        if (cfg.kt > 0.0) {
                            for (int d = 0; d < 3; ++d)
                                delta_t[d] = -(ft_hi[d] + gt_eff * vt[d]) / cfg.kt;
                        } else {
                            delta_t[0] = delta_t[1] = delta_t[2] = 0.0;
                        }
                    }
                }
            } else {
                delta_t[0] = delta_t[1] = delta_t[2] = 0.0;
            }

            if (nb_delta) {
                for (int d = 0; d < 3; ++d) nb_delta[d] = delta_t[d];
            } else {
                ContactHistory& hrec = pp_hist_[key];
                for (int d = 0; d < 3; ++d) hrec.delta_t[d] = delta_t[d];
                hrec.last_step = cur_step;
            }

            const double force_hi[3] = {
                fn*nvec[0] + ft_hi[0],
                fn*nvec[1] + ft_hi[1],
                fn*nvec[2] + ft_hi[2]
            };
            const double force_lo[3] = {-force_hi[0], -force_hi[1], -force_hi[2]};
            double torque_lo[3], torque_hi[3];
            cross3(rlo_c, force_lo, torque_lo);
            cross3(rhi_c, force_hi, torque_hi);

            const bool local_is_lo = (pi.id == id_lo);
            const double* fi = local_is_lo ? force_lo  : force_hi;
            const double* ti = local_is_lo ? torque_lo : torque_hi;
            for (int d = 0; d < 3; ++d) {
                pi.demf[d]      += fi[d];
                pi.demtorque[d] += ti[d];
            }
            if (!remote_pair) {
                const double* fj = local_is_lo ? force_hi  : force_lo;
                const double* tj = local_is_lo ? torque_hi : torque_lo;
                for (int d = 0; d < 3; ++d) {
                    pts[jloc].demf[d]      += fj[d];
                    pts[jloc].demtorque[d] += tj[d];
                }
            } else if (rank < owner_j) {
                ContactHistoryUpdate msg{};
                msg.id_lo = key.id_lo; msg.id_hi = key.id_hi;
                for (int d = 0; d < 3; ++d) msg.delta_t[d] = delta_t[d];
                msg.last_step = cur_step;
                hist_slist[owner_j].push_back(msg);
                hist_scnt[owner_j]++;
            }
        };

        for (int i = 0; i < np; ++i) {
            PointParticle& pi = pts[i];
            if (!pi.active) continue;
            if (use_nb) {
                const int e0 = dem_pairs_off_[pi.id];
                const int e1 = dem_pairs_off_[pi.id + 1];
                for (int e = e0; e < e1; ++e) {
                    ContactNeighborPair& pr = dem_pairs_[e];
                    const int j = dem_id2idx_[pr.id_hi];
                    if (j < 0 || !pts[j].active) continue;
                    do_pair(i, false, j, pr.id_hi, rank,
                            pts[j].x, pts[j].v, pts[j].omega,
                            pts[j].radius, pts[j].mass, pr.delta_t);
                }
                if (nranks == 1) continue;
            }
            int ix, iy, iz; bin_coords(pi.x, ix, iy, iz);
            for (int kk = std::max(0, iz-1); kk <= std::min(nbz-1, iz+1); ++kk)
              for (int jj = std::max(0, iy-1); jj <= std::min(nby-1, iy+1); ++jj)
                for (int ii = std::max(0, ix-1); ii <= std::min(nbx-1, ix+1); ++ii) {
                    const int b = (kk*nby + jj)*nbx + ii;
                    for (int m = bin_off_[b]; m < bin_off_[b + 1]; ++m) {
                        const BinEntry& entry = bin_entries_[m];
                        const bool remote_pair = (entry.kind == 1);
                        if (use_nb && !remote_pair) continue;
                        if (!remote_pair && entry.index <= i) continue;
                        if (remote_pair) {
                            const DemGhost& g = ghost_buf[entry.index];
                            do_pair(i, true, -1, g.id, g.owner,
                                    g.x, g.v, g.omega, g.radius, g.mass, nullptr);
                        } else {
                            const PointParticle& pj = pts[entry.index];
                            if (!pj.active) continue;
                            do_pair(i, false, entry.index, pj.id, rank,
                                    pj.x, pj.v, pj.omega, pj.radius, pj.mass, nullptr);
                        }
                    }
                }
        }

        if (nranks > 1) {
            std::vector<int> hist_rcnt(nranks, 0);
            MPI_Alltoall(hist_scnt.data(), 1, MPI_INT,
                         hist_rcnt.data(), 1, MPI_INT, cart);
            int stot = 0, rtot = 0;
            std::vector<int> sdisp(nranks, 0), rdisp(nranks, 0);
            for (int r = 0; r < nranks; ++r) {
                sdisp[r] = stot; rdisp[r] = rtot;
                stot += hist_scnt[r]; rtot += hist_rcnt[r];
            }
            std::vector<ContactHistoryUpdate> sbuf(stot), rbuf(rtot);
            for (int r = 0; r < nranks; ++r)
                std::copy(hist_slist[r].begin(), hist_slist[r].end(),
                          sbuf.begin() + sdisp[r]);
            const int hsz = static_cast<int>(sizeof(ContactHistoryUpdate));
            std::vector<int> sb(nranks), rb(nranks), sd(nranks), rd(nranks);
            for (int r = 0; r < nranks; ++r) {
                sb[r] = hist_scnt[r]*hsz; rb[r] = hist_rcnt[r]*hsz;
                sd[r] = sdisp[r]*hsz;     rd[r] = rdisp[r]*hsz;
            }
            MPI_Alltoallv(stot ? sbuf.data() : nullptr,
                          sb.data(), sd.data(), MPI_BYTE,
                          rtot ? rbuf.data() : nullptr,
                          rb.data(), rd.data(), MPI_BYTE, cart);
            for (const auto& u : rbuf) {
                ContactHistory& h = pp_hist_[ContactKey{u.id_lo, u.id_hi}];
                for (int d = 0; d < 3; ++d) h.delta_t[d] = u.delta_t[d];
                h.last_step = u.last_step;
            }
        }

        // ---- Particle-wall LSD + tangential-history contacts ----
        for (int i = 0; i < np; ++i) {
            PointParticle& p = pts[i];
            if (!p.active) continue;
            for (int d = 0; d < (is2d ? 2 : 3); ++d) {
                if (is_periodic_axis(d)) continue;
                for (int side = 0; side < 2; ++side) {
                    const int face = 2 * d + side;
                    if (!is_wall(bc[face])) continue;
                    const double dist = (side == 0) ? (p.x[d] - glo[d])
                                                    : (ghi[d] - p.x[d]);
                    const double overlap = p.radius - dist;
                    if (overlap <= 0.0) continue;

                    double nvec[3] = {0.0, 0.0, 0.0};
                    nvec[d] = (side == 0) ? -1.0 : 1.0;   // outward into wall
                    const double rc[3] = {p.radius*nvec[0], p.radius*nvec[1], p.radius*nvec[2]};
                    double wcr[3]; cross3(p.omega, rc, wcr);
                    const double vc[3] = {p.v[0]+wcr[0], p.v[1]+wcr[1], p.v[2]+wcr[2]};
                    const double vn = vc[0]*nvec[0] + vc[1]*nvec[1] + vc[2]*nvec[2];
                    const double damp_cap = p.mass / dt_eff;
                    const double gn_eff = std::min(cfg.gn, damp_cap);
                    const double gt_eff = std::min(cfg.gt, damp_cap);
                    double fn = cfg.kn * overlap + gn_eff * vn;
                    if (fn < 0.0) fn = 0.0;

                    WallContactKey wkey{p.id, face};
                    ContactHistory& h = wall_hist_[wkey];
                    const double vt[3] = {
                        vc[0] - vn*nvec[0],
                        vc[1] - vn*nvec[1],
                        vc[2] - vn*nvec[2]
                    };
                    double delta_t[3] = {h.delta_t[0], h.delta_t[1], h.delta_t[2]};
                    update_tangential_history(delta_t, nvec, vt, dt_eff);

                    double ft[3]{};
                    if (cfg.kt > 0.0 || cfg.gt > 0.0) {
                        for (int k = 0; k < 3; ++k)
                            ft[k] = -cfg.kt * delta_t[k] - gt_eff * vt[k];
                        if (cfg.mu > 0.0 && fn > 0.0) {
                            const double ftmag = norm3(ft);
                            const double ftmax = cfg.mu * fn;
                            if (ftmag > ftmax && ftmag > tiny) {
                                const double scale = ftmax / ftmag;
                                for (int k = 0; k < 3; ++k) ft[k] *= scale;
                                if (cfg.kt > 0.0) {
                                    for (int k = 0; k < 3; ++k)
                                        delta_t[k] = -(ft[k] + gt_eff * vt[k]) / cfg.kt;
                                } else {
                                    delta_t[0] = delta_t[1] = delta_t[2] = 0.0;
                                }
                            }
                        }
                    } else {
                        delta_t[0] = delta_t[1] = delta_t[2] = 0.0;
                    }
                    for (int k = 0; k < 3; ++k) h.delta_t[k] = delta_t[k];
                    h.last_step = cur_step;

                    if (fn > 0.0) {
                        double tq[3]; cross3(rc, ft, tq);
                        for (int k = 0; k < 3; ++k) {
                            p.demf[k]      += -fn * nvec[k] + ft[k];
                            p.demtorque[k] += tq[k];
                        }
                    }
                }
            }
        }

        for (auto it = pp_hist_.begin(); it != pp_hist_.end(); ) {
            if (it->second.last_step != cur_step) it = pp_hist_.erase(it);
            else ++it;
        }
        for (auto it = wall_hist_.begin(); it != wall_hist_.end(); ) {
            if (it->second.last_step != cur_step) it = wall_hist_.erase(it);
            else ++it;
        }
    }

    /// Load particle file + distribute to owning ranks.  Line format
    /// (SPARTA): id type x y z vx vy vz diameter temperature rho cp
    void init(const PointParticleConfig& c, const CartesianBlock& g,
              const std::array<int,3>& dm,
              const std::array<BoundaryKind,6>& bk, MPI_Comm ct,
              const SurfTable& sf,
              const std::vector<surf::TriangulatedSurface>& ms,
              const GasMixture& gs) {
        cfg = c; surf = &sf; meshes = &ms; gas = &gs;
        cart = ct;
        int ini = 0;
        MPI_Initialized(&ini);
        if (!ini) MPI_Init(nullptr, nullptr);   // test binaries skip it
        MPI_Comm_rank(cart, &rank);
        MPI_Comm_size(cart, &nranks);
        for (int d = 0; d < 3; ++d) {
            glo[d] = g.glo[d]; ghi[d] = g.ghi[d]; dx[d] = g.dx[d];
            nglob[d] = g.n_global[d]; nloc[d] = g.n_local[d];
            i0[d] = g.i0[d]; dims[d] = dm[d];
            // uniform start-up partition (replaced by update_partition on
            // a load-balance repartition)
            const Index base = nglob[d] / dims[d];
            const Index rem  = nglob[d] % dims[d];
            cuts_[d].resize(static_cast<std::size_t>(dims[d]) + 1);
            for (int c = 0; c <= dims[d]; ++c)
                cuts_[d][c] = c * base + std::min<Index>(c, rem);
        }
        n_cells_local_ = nloc[0] * nloc[1] * nloc[2];
        cell_slot_.assign(static_cast<std::size_t>(n_cells_local_), -1);
        dep_slot_.assign(static_cast<std::size_t>(n_cells_local_), -1);
        cell_seen_.assign(static_cast<std::size_t>(n_cells_local_), 0);
        if (cfg.smooth > 1) {
            ema_vec_.assign(static_cast<std::size_t>(n_cells_local_), GasCellMoments{});
            ema_seeded_.assign(static_cast<std::size_t>(n_cells_local_), 0);
        }
        bc = bk;
        ema_alpha_ = 2.0 / (cfg.smooth + 1.0);

        if (cfg.drag == 0) drag_tbl_.load(cfg.drag_table, "drag");
        if (cfg.temperature && cfg.heat == 0)
            heat_tbl_.load(cfg.heat_table, "heat");
        // VSS reference viscosity per species (Gallis et al. 2001).
        for (int k = 0; k < gas->n; ++k) {
            const auto& sp = gas->sp[k];
            sp_muref[k] = 15 * std::sqrt(M_PI * sp.mass * kBoltzmann *
                                         sp.t_ref) /
                          (2 * M_PI * sp.d_ref * sp.d_ref *
                           (5 - 2*sp.omega) * (7 - 2*sp.omega));
        }

        // Every rank reads the file and keeps its own particles.
        std::ifstream f(cfg.file);
        if (!f)
            throw std::runtime_error("point_particles: cannot open '" +
                                     cfg.file + "'");
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            PointParticle p;
            double d, rho;
            if (std::sscanf(line.c_str(),
                            "%d %d %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",
                            &p.id, &p.type,
                            &p.x[0], &p.x[1], &p.x[2],
                            &p.v[0], &p.v[1], &p.v[2],
                            &d, &p.temp, &rho, &p.cp) != 12)
                throw std::runtime_error(
                    "point_particles: malformed line '" + line + "'");
            if (d <= 0 || rho <= 0 || p.cp <= 0)
                throw std::runtime_error(
                    "point_particles: invalid diameter/rho/cp");
            p.radius  = 0.5 * d;
            p.rho_mat = rho;
            p.mass    = rho * M_PI * d*d*d / 6.0;
            p.moment  = 0.4 * p.mass * p.radius * p.radius;
            if (!wrap(p.x)) continue;
            Index gix[3]; cell_triple(p.x, gix);
            if (owner_of(gix) != rank) continue;
            Index lc[3];
            for (int dd = 0; dd < 3; ++dd) lc[dd] = gix[dd] - i0[dd];
            p.icell = static_cast<int>(
                lc[0] + nloc[0] * (lc[1] + nloc[1] * lc[2]));
            pts.push_back(p);
        }
        Index nl = static_cast<Index>(pts.size());
        MPI_Allreduce(&nl, &nactive, 1, MPI_INT32_T, MPI_SUM, cart);
    }

    /// Unique local cell indices containing owned active particles.
    /// Uses an O(N_pp) flat bitmap instead of copying and sorting all N_pp
    /// cell indices every coupling step.
    std::vector<int> needed_cells() const {
        touched_cells_.clear();
        for (const auto& p : pts) {
            if (!p.active || p.icell < 0 || p.icell >= n_cells_local_) continue;
            if (!cell_seen_[p.icell]) {
                cell_seen_[p.icell] = 1;
                touched_cells_.push_back(p.icell);
            }
        }
        for (int c : touched_cells_) cell_seen_[c] = 0;
        std::sort(touched_cells_.begin(), touched_cells_.end());
        return touched_cells_;
    }

    /// Integrate owned particles over dt_eff under the gathered cell
    /// states (cells/states parallel arrays from pp_gather), and return
    /// the per-cell feedback ledger (merged: one Deposit per cell).
    /// Zero unordered_map allocations: uses O(1) flat cell-indexed tables.
    std::vector<InterphaseDeposit> couple(double dt_eff,
                                const std::vector<int>& cells,
                                const std::vector<GasCellMoments>& states) {
        const bool use_ema = cfg.smooth > 1;
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const int c = cells[i];
            if (c < 0 || c >= n_cells_local_) continue;
            cell_slot_[c] = static_cast<int>(i);
            if (use_ema) {
                const GasCellMoments& s = states[i];
                if (!ema_seeded_[c]) {
                    ema_vec_[c] = s;
                    ema_seeded_[c] = 1;
                } else {
                    GasCellMoments& a = ema_vec_[c];
                    a.n = s.n;
                    for (int d = 0; d < 3; ++d)
                        a.u[d] += ema_alpha_ * (s.u[d] - a.u[d]);
                    a.temp      += ema_alpha_*(s.temp      - a.temp);
                    a.rho       += ema_alpha_*(s.rho       - a.rho);
                    a.mmean     += ema_alpha_*(s.mmean     - a.mmean);
                    a.mu        += ema_alpha_*(s.mu        - a.mu);
                    a.kappa     += ema_alpha_*(s.kappa     - a.kappa);
                    a.lambda    += ema_alpha_*(s.lambda    - a.lambda);
                    a.rsp       += ema_alpha_*(s.rsp       - a.rsp);
                    a.cpmix     += ema_alpha_*(s.cpmix     - a.cpmix);
                    a.gamma_mix += ema_alpha_*(s.gamma_mix - a.gamma_mix);
                    a.wmix      += ema_alpha_*(s.wmix      - a.wmix);
                    a.prandtl   += ema_alpha_*(s.prandtl   - a.prandtl);
                    for (int k = 0; k < 8; ++k)
                        a.nrho[k] += ema_alpha_*(s.nrho[k] - a.nrho[k]);
                }
            }
        }

        compute_dem_forces(dt_eff);

        dep_out_.clear();
        const double tiny = 1e-14;

        for (auto& p : pts) {
            if (!p.active) continue;
            const int dep_cell = p.icell;   // deposit where force sampled
            const GasCellMoments* gs = nullptr;
            if (dep_cell >= 0 && dep_cell < n_cells_local_) {
                const int slot = cell_slot_[dep_cell];
                if (slot >= 0)
                    gs = use_ema ? &ema_vec_[dep_cell] : &states[slot];
            }
            double a[3] = {cfg.gravity[0], cfg.gravity[1], cfg.gravity[2]};
            double fgas[3] = {0, 0, 0};     // force ON THE GAS [N]
            double dvg[3] = {0, 0, 0};      // p's dv/dt from gas force only
            double qconv_rate = 0.0;        // heat rate INTO particle [W]
            if (gs && gs->n > 0 && gs->rho > 0 && gs->mmean > 0) {
                const double vr[3] = {p.v[0] - gs->u[0],
                                      p.v[1] - gs->u[1],
                                      p.v[2] - gs->u[2]};
                const double vr2  = vr[0]*vr[0] + vr[1]*vr[1] + vr[2]*vr[2];
                const double vmag = std::sqrt(vr2);
                const double vth = std::sqrt(2.0 * kBoltzmann * gs->temp /
                                             gs->mmean + 1e-30);
                const double sr = vmag / vth;
                const double dp = 2.0 * p.radius;
                const double ap = M_PI * p.radius * p.radius;
                const double cd = (cfg.drag == 1)
                    ? singh_cd(*gs, vmag, dp, p.temp)
                    : drag_tbl_.at(sr);
                const double fd = 0.5 * gs->rho * vr2 * ap * cd;
                if (vmag > 0 && fd > 0) {
                    for (int d = 0; d < 3; ++d) {
                        fgas[d] = fd * vr[d] / vmag;   // drag pushes gas
                        a[d]   -= fgas[d] / p.mass;    // pp feels -f
                        dvg[d]  = -fgas[d] / p.mass;
                    }
                }
                if (cfg.temperature) {
                    if (cfg.heat == 1) {
                        qconv_rate = gss_heat_rate(*gs, vmag, dp, p.temp);
                    } else {
                        const double st = heat_tbl_.at(sr);
                        const double taw = gs->temp +
                            0.5 * vr2 / (gs->cpmix + 1e-30);
                        qconv_rate = gs->rho * vmag * gs->cpmix *
                                     (taw - p.temp) * ap * st;
                    }
                }
            }
            if (cfg.dem) {
                for (int d = 0; d < 3; ++d) a[d] += p.demf[d] / p.mass;
            }
            double alpha[3] = {0.0, 0.0, 0.0};
            if (cfg.dem && p.moment > 0.0) {
                for (int d = 0; d < 3; ++d)
                    alpha[d] = p.demtorque[d] / p.moment;
            }

            // --- ballistic walk over dt_eff: outflow kill, wall clamp
            //     (when DEM is off; when DEM is on walls act via soft-sphere
            //     springs and only center escape is clamped), periodic wrap,
            //     specular surf bounce ---
            double trem = dt_eff, used = 0.0;
            const double v0[3] = {p.v[0], p.v[1], p.v[2]};
            int nbounce = 0;
            while (trem > tiny && p.active) {
                double thit = trem + 1.0; int hface = -1;
                for (int d = 0; d < 3; ++d) {
                    if (is_periodic_axis(d)) continue;
                    for (int side = 0; side < 2; ++side) {
                        const int face = 2*d + side;
                        const bool outflow = (bc[face] == BoundaryKind::Outlet ||
                                              bc[face] == BoundaryKind::Inlet);
                        if (!outflow && (cfg.dem || !is_wall(bc[face])))
                            continue;
                        const double tgt = side ? ghi[d] : glo[d];
                        double tc = -1;
                        if (std::fabs(a[d]) < 1e-20) {
                            if (std::fabs(p.v[d]) > 1e-20)
                                tc = (tgt - p.x[d]) / p.v[d];
                        } else {
                            const double qa = 0.5*a[d], qb = p.v[d],
                                         qc = p.x[d] - tgt;
                            const double disc = qb*qb - 4*qa*qc;
                            if (disc >= 0) {
                                const double sq = std::sqrt(disc);
                                const double t1 = (-qb - sq)/(2*qa),
                                             t2 = (-qb + sq)/(2*qa);
                                if (t1 > tiny) tc = t1;
                                if (t2 > tiny && (tc < 0 || t2 < tc)) tc = t2;
                            }
                        }
                        if (tc > tiny && tc <= trem + tiny && tc < thit) {
                            thit = tc; hface = face;
                        }
                    }
                }
                // earliest body entry along the segment
                double tseg = thit < trem ? thit : trem;
                double xs[3] = {p.x[0] + p.v[0]*tseg + 0.5*a[0]*tseg*tseg,
                                p.x[1] + p.v[1]*tseg + 0.5*a[1]*tseg*tseg,
                                p.x[2] + p.v[2]*tseg + 0.5*a[2]*tseg*tseg};
                int    bhit = -1; double tbhit = 0;
                if (cfg.surf && surf) {
                    for (std::uint8_t b = 0; b < surf->n; ++b) {
                        const auto& bd = surf->body[b];
                        if (level_host(bd, p.x) < 0) continue;   // inside
                        if (level_host(bd, xs) >= 0) continue;   // no entry
                        double lo = 0, hi = tseg;
                        for (int it = 0; it < 40; ++it) {
                            const double mid = 0.5*(lo + hi);
                            const double xm[3] = {
                                p.x[0] + p.v[0]*mid + 0.5*a[0]*mid*mid,
                                p.x[1] + p.v[1]*mid + 0.5*a[1]*mid*mid,
                                p.x[2] + p.v[2]*mid + 0.5*a[2]*mid*mid};
                            if (level_host(bd, xm) < 0) hi = mid;
                            else                        lo = mid;
                        }
                        const double t = 0.5*(lo + hi);
                        const double xh[3] = {
                            p.x[0] + p.v[0]*t + 0.5*a[0]*t*t,
                            p.x[1] + p.v[1]*t + 0.5*a[1]*t*t,
                            p.x[2] + p.v[2]*t + 0.5*a[2]*t*t};
                        double nrm[3]; normal_host(bd, xh, nrm);
                        const double vn =
                            (p.v[0] + a[0]*t)*nrm[0] +
                            (p.v[1] + a[1]*t)*nrm[1] +
                            (p.v[2] + a[2]*t)*nrm[2];
                        if (vn < 0 && (bhit < 0 || t < tbhit)) {
                            bhit = b; tbhit = t;
                        }
                    }
                }

                const double dt2 = (bhit >= 0) ? tbhit
                                   : (hface >= 0 ? thit : trem);
                for (int d = 0; d < 3; ++d) {
                    p.x[d]     += p.v[d]*dt2 + 0.5*a[d]*dt2*dt2;
                    p.v[d]     += a[d]*dt2;
                    p.omega[d] += alpha[d]*dt2;
                }
                if (cfg.temperature && p.mass > 0 && p.cp > 0)
                    p.temp += dt2 * qconv_rate / (p.mass * p.cp);
                trem -= dt2; used += dt2;

                if (bhit >= 0) {
                    double nrm[3]; normal_host(surf->body[bhit], p.x, nrm);
                    const double vn = p.v[0]*nrm[0] + p.v[1]*nrm[1] +
                                      p.v[2]*nrm[2];
                    if (vn < 0) {
                        const double j = (1 + cfg.surf_e) * vn;
                        for (int d = 0; d < 3; ++d) p.v[d] -= j*nrm[d];
                    }
                    for (int d = 0; d < 3; ++d)
                        p.x[d] += nrm[d] * 1e-9;
                    if (++nbounce > 32) break;
                    continue;
                }
                if (hface >= 0) {
                    if (bc[hface] == BoundaryKind::Outlet ||
                        bc[hface] == BoundaryKind::Inlet) {
                        p.active = 0; break;
                    }
                    const int d = hface / 2, side = hface & 1;
                    p.x[d] = side ? ghi[d] - 1e-12 : glo[d] + 1e-12;
                    if (p.v[d] * (side ? 1 : -1) > 0) p.v[d] = 0;
                    continue;
                }
                break;
            }

            // ledger: gas-force work on the particle + heat into the
            // particle + force on gas.  Gravity/DEM work stays in the solid
            // phase (SPARTA Eq. 15 convention).
            if (used > 0 && dep_cell >= 0 && dep_cell < n_cells_local_) {
                const double dv[3] = {dvg[0]*used, dvg[1]*used,
                                      dvg[2]*used};
                const double dke =
                    p.mass * (v0[0]*dv[0] + v0[1]*dv[1] + v0[2]*dv[2]) +
                    0.5 * p.mass * (dv[0]*dv[0] + dv[1]*dv[1] +
                                    dv[2]*dv[2]);
                const double dint = cfg.temperature ? qconv_rate * used : 0.0;
                int dslot = dep_slot_[dep_cell];
                if (dslot < 0) {
                    dslot = static_cast<int>(dep_out_.size());
                    dep_slot_[dep_cell] = dslot;
                    InterphaseDeposit nd{};
                    nd.cell = dep_cell;
                    dep_out_.push_back(nd);
                }
                InterphaseDeposit& d = dep_out_[dslot];
                const double frac = used / dt_eff;
                for (int k = 0; k < 3; ++k) {
                    d.f[k] += fgas[k] * frac;
                    cum_imp[k] -= cfg.fnum_s * fgas[k] * used;
                }
                d.dke  += dke;
                d.dint += dint;
                cum_heat += cfg.fnum_s * dint;
            }

            if (!p.active) continue;
            // Safety clamp if a soft-wall DEM particle's center overshot a
            // reflecting wall face (SPARTA fix_point_particle.cpp:2464-2474).
            for (int d = 0; d < 3; ++d) {
                if (is_periodic_axis(d)) continue;
                if (is_wall(bc[2*d]) && p.x[d] < glo[d]) {
                    p.x[d] = glo[d] + 1e-12;
                    if (p.v[d] < 0.0) p.v[d] = 0.0;
                }
                if (is_wall(bc[2*d+1]) && p.x[d] > ghi[d]) {
                    p.x[d] = ghi[d] - 1e-12;
                    if (p.v[d] > 0.0) p.v[d] = 0.0;
                }
            }
            if (!wrap(p.x)) { p.active = 0; continue; }
            Index gix[3]; cell_triple(p.x, gix);
            Index lc[3];
            for (int d = 0; d < 3; ++d) lc[d] = gix[d] - i0[d];
            p.icell = static_cast<int>(
                lc[0] + nloc[0] * (lc[1] + nloc[1] * lc[2]));
        }

        // Reset only the touched slots in cell_slot_ and dep_slot_
        for (int c : cells)
            if (c >= 0 && c < n_cells_local_) cell_slot_[c] = -1;
        for (const auto& d : dep_out_)
            if (d.cell >= 0 && d.cell < n_cells_local_) dep_slot_[d.cell] = -1;
        return dep_out_;
    }

    /// Re-home particles whose position crossed into another rank's
    /// block.  Single-rank runs compact in-place with zero MPI or heap alloc.
    void migrate() {
        if (nranks == 1) {
            std::size_t w = 0;
            for (std::size_t r = 0; r < pts.size(); ++r) {
                if (!pts[r].active) continue;
                if (w != r) pts[w] = pts[r];
                ++w;
            }
            if (w != pts.size()) {
                pts.resize(w);
                dem_nb_valid_ = false;
            }
            nactive = static_cast<Index>(pts.size());
            return;
        }
        std::vector<PointParticle> keep;
        std::vector<std::vector<PointParticle>> send(nranks);
        for (auto& p : pts) {
            if (!p.active) continue;
            Index gix[3]; cell_triple(p.x, gix);
            const int o = owner_of(gix);
            if (o == rank) keep.push_back(p);
            else           send[o].push_back(p);
        }
        std::vector<int> scnt(nranks, 0), rcnt(nranks, 0);
        for (int r = 0; r < nranks; ++r)
            scnt[r] = static_cast<int>(send[r].size());
        MPI_Alltoall(scnt.data(), 1, MPI_INT, rcnt.data(), 1, MPI_INT,
                     cart);
        std::vector<int> soff(nranks, 0), roff(nranks, 0);
        int st = 0, rt = 0;
        for (int r = 0; r < nranks; ++r) {
            soff[r] = st; roff[r] = rt; st += scnt[r]; rt += rcnt[r];
        }
        std::vector<PointParticle> sbuf(st), rbuf(rt);
        for (int r = 0; r < nranks; ++r)
            std::copy(send[r].begin(), send[r].end(),
                      sbuf.begin() + soff[r]);
        const int psz = static_cast<int>(sizeof(PointParticle));
        std::vector<int> sbytes(nranks), rbytes(nranks),
                         soff_b(nranks), roff_b(nranks);
        for (int r = 0; r < nranks; ++r) {
            sbytes[r] = scnt[r] * psz; rbytes[r] = rcnt[r] * psz;
            soff_b[r] = soff[r] * psz; roff_b[r] = roff[r] * psz;
        }
        MPI_Alltoallv(sbuf.data(), sbytes.data(), soff_b.data(), MPI_BYTE,
                      rbuf.data(), rbytes.data(), roff_b.data(), MPI_BYTE,
                      cart);
        for (auto& p : rbuf) {
            Index gix[3]; cell_triple(p.x, gix);
            if (owner_of(gix) != rank) continue;
            Index lc[3];
            for (int d = 0; d < 3; ++d) lc[d] = gix[d] - i0[d];
            p.icell = static_cast<int>(
                lc[0] + nloc[0] * (lc[1] + nloc[1] * lc[2]));
            p.active = 1;
            keep.push_back(p);
        }
        if (st > 0 || rt > 0) dem_nb_valid_ = false;
        pts.swap(keep);
        Index nl = static_cast<Index>(pts.size());
        MPI_Allreduce(&nl, &nactive, 1, MPI_INT32_T, MPI_SUM, cart);
    }

    /// Gather all active particles onto rank 0, sorted by id.
    std::vector<PointParticle> gather_all() const {
        std::vector<PointParticle> loc;
        loc.reserve(pts.size());
        for (const auto& p : pts)
            if (p.active) loc.push_back(p);
        const int nl = static_cast<int>(loc.size());
        const int sz = sizeof(PointParticle);
        std::vector<int> cnt(nranks, 0), off(nranks, 0);
        MPI_Gather(&nl, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, cart);
        int tot = 0;
        for (int r = 0; r < nranks; ++r) { off[r] = tot; tot += cnt[r]; }
        std::vector<PointParticle> all(rank == 0 ? tot : 0);
        std::vector<int> cb(nranks, 0), ob(nranks, 0);
        for (int r = 0; r < nranks; ++r) { cb[r] = cnt[r]*sz; ob[r] = off[r]*sz; }
        MPI_Gatherv(nl ? loc.data() : nullptr, nl*sz, MPI_BYTE,
                    rank == 0 && tot ? all.data() : nullptr,
                    cb.data(), ob.data(), MPI_BYTE, 0, cart);
        if (rank == 0) {
            std::sort(all.begin(), all.end(),
                      [](const PointParticle& a, const PointParticle& b) {
                          return a.id < b.id;
                      });
        }
        return all;
    }

    /// Append all particles' state to a CSV on rank 0 (gatherv).
    void dump_traj(std::ofstream& os, int step, double t) const {
        auto all = gather_all();
        if (rank != 0) return;
        for (const auto& p : all)
            os << step << ',' << t << ',' << p.id << ','
               << p.x[0] << ',' << p.x[1] << ',' << p.x[2] << ','
               << p.v[0] << ',' << p.v[1] << ',' << p.v[2] << ','
               << p.temp << '\n';
    }

    /// Write an HDF5 + XDMF point-particle snapshot on rank 0
    /// (port of SPARTA DumpPointParticleHDF5::write).
    void dump_h5(const std::string& prefix, int step, double time) const {
        auto all = gather_all();
        if (rank != 0) return;

        const std::string h5file   = fmt::format("{}_{:06d}.h5",   prefix, step);
        const std::string xdmffile = fmt::format("{}_{:06d}.xdmf", prefix, step);
        if (const auto parent = std::filesystem::path(h5file).parent_path();
            !parent.empty())
            std::filesystem::create_directories(parent);

        const std::size_t nrec = all.size();
        std::vector<std::int64_t> ids(nrec);
        std::vector<std::int32_t> types(nrec);
        std::vector<double> coords(3*nrec), velocity(3*nrec), omega(3*nrec),
                            dem_force(3*nrec), dem_torque(3*nrec),
                            diameter(nrec), mass(nrec), temperature(nrec),
                            rho_material(nrec), cp(nrec);
        for (std::size_t i = 0; i < nrec; ++i) {
            const auto& p = all[i];
            ids[i]          = p.id;
            types[i]        = p.type;
            diameter[i]     = 2.0 * p.radius;
            mass[i]         = p.mass;
            temperature[i]  = p.temp;
            rho_material[i] = p.rho_mat;
            cp[i]           = p.cp;
            for (int d = 0; d < 3; ++d) {
                coords[3*i + d]     = p.x[d];
                velocity[3*i + d]   = p.v[d];
                omega[3*i + d]      = p.omega[d];
                dem_force[3*i + d]  = p.demf[d];
                dem_torque[3*i + d] = p.demtorque[d];
            }
        }

        hid_t file = H5Fcreate(h5file.c_str(), H5F_ACC_TRUNC,
                               H5P_DEFAULT, H5P_DEFAULT);
        if (file < 0)
            throw std::runtime_error("pp::dump_h5: cannot create '" + h5file + "'");

        auto wr1_f64 = [&](const char* name, const std::vector<double>& v) {
            hsize_t dims[1] = {static_cast<hsize_t>(v.size())};
            hid_t sp = H5Screate_simple(1, dims, nullptr);
            hid_t ds = H5Dcreate2(file, name, H5T_NATIVE_DOUBLE, sp,
                                  H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (!v.empty())
                H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                         H5P_DEFAULT, v.data());
            H5Dclose(ds); H5Sclose(sp);
        };
        auto wr1_i64 = [&](const char* name, const std::vector<std::int64_t>& v) {
            hsize_t dims[1] = {static_cast<hsize_t>(v.size())};
            hid_t sp = H5Screate_simple(1, dims, nullptr);
            hid_t ds = H5Dcreate2(file, name, H5T_NATIVE_INT64, sp,
                                  H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (!v.empty())
                H5Dwrite(ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL,
                         H5P_DEFAULT, v.data());
            H5Dclose(ds); H5Sclose(sp);
        };
        auto wr1_i32 = [&](const char* name, const std::vector<std::int32_t>& v) {
            hsize_t dims[1] = {static_cast<hsize_t>(v.size())};
            hid_t sp = H5Screate_simple(1, dims, nullptr);
            hid_t ds = H5Dcreate2(file, name, H5T_NATIVE_INT32, sp,
                                  H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (!v.empty())
                H5Dwrite(ds, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL,
                         H5P_DEFAULT, v.data());
            H5Dclose(ds); H5Sclose(sp);
        };
        auto wr2_f64 = [&](const char* name, const std::vector<double>& v,
                           hsize_t nrow, hsize_t ncol) {
            hsize_t dims[2] = {nrow, ncol};
            hid_t sp = H5Screate_simple(2, dims, nullptr);
            hid_t ds = H5Dcreate2(file, name, H5T_NATIVE_DOUBLE, sp,
                                  H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (!v.empty())
                H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                         H5P_DEFAULT, v.data());
            H5Dclose(ds); H5Sclose(sp);
        };

        wr1_i64("id",           ids);
        wr1_i32("type",         types);
        wr2_f64("coords",       coords,     static_cast<hsize_t>(nrec), 3);
        wr2_f64("velocity",     velocity,   static_cast<hsize_t>(nrec), 3);
        wr2_f64("omega",        omega,      static_cast<hsize_t>(nrec), 3);
        wr2_f64("dem_force",    dem_force,  static_cast<hsize_t>(nrec), 3);
        wr2_f64("dem_torque",   dem_torque, static_cast<hsize_t>(nrec), 3);
        wr1_f64("diameter",     diameter);
        wr1_f64("mass",         mass);
        wr1_f64("temperature",  temperature);
        wr1_f64("rho_material", rho_material);
        wr1_f64("cp",           cp);
        H5Fclose(file);

        const std::string h5base =
            std::filesystem::path(h5file).filename().string();
        std::ofstream xmf(xdmffile, std::ios::out | std::ios::trunc);
        xmf << "<?xml version=\"1.0\" ?>\n"
            << "<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>\n"
            << "<Xdmf Version=\"3.0\">\n"
            << "  <Domain>\n"
            << "    <Grid Name=\"point_particles\" GridType=\"Uniform\">\n"
            << "      <Time Value=\"" << time << "\"/>\n"
            << "      <Topology TopologyType=\"Polyvertex\" NumberOfElements=\""
            << nrec << "\"/>\n"
            << "      <Geometry GeometryType=\"XYZ\">\n"
            << "        <DataItem Dimensions=\"" << nrec
            << " 3\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">"
            << h5base << ":/coords</DataItem>\n"
            << "      </Geometry>\n";
        auto attr_s = [&](const char* nm, const char* tp, int prec) {
            xmf << "      <Attribute Name=\"" << nm
                << "\" AttributeType=\"Scalar\" Center=\"Node\">\n"
                << "        <DataItem Dimensions=\"" << nrec
                << "\" NumberType=\"" << tp << "\" Precision=\"" << prec
                << "\" Format=\"HDF\">" << h5base << ":/" << nm
                << "</DataItem>\n      </Attribute>\n";
        };
        auto attr_v = [&](const char* nm) {
            xmf << "      <Attribute Name=\"" << nm
                << "\" AttributeType=\"Vector\" Center=\"Node\">\n"
                << "        <DataItem Dimensions=\"" << nrec
                << " 3\" NumberType=\"Float\" Precision=\"8\" Format=\"HDF\">"
                << h5base << ":/" << nm << "</DataItem>\n      </Attribute>\n";
        };
        attr_s("id", "Int", 8);
        attr_s("type", "Int", 4);
        attr_v("velocity");
        attr_v("omega");
        attr_v("dem_force");
        attr_v("dem_torque");
        attr_s("diameter", "Float", 8);
        attr_s("mass", "Float", 8);
        attr_s("temperature", "Float", 8);
        attr_s("rho_material", "Float", 8);
        attr_s("cp", "Float", 8);
        xmf << "    </Grid>\n  </Domain>\n</Xdmf>\n";
    }

    /// Per-coupling-step diagnostics line (call on all ranks; prints on root).
    void print_diag(FILE* f) const {
        double lp[3] = {}, lke = 0, lth = 0;
        for (const auto& p : pts) {
            if (!p.active) continue;
            for (int d = 0; d < 3; ++d) lp[d] += p.mass * p.v[d];
            lke += 0.5 * p.mass * (p.v[0]*p.v[0] + p.v[1]*p.v[1] +
                                   p.v[2]*p.v[2]) +
                   0.5 * p.moment * (p.omega[0]*p.omega[0] +
                                     p.omega[1]*p.omega[1] +
                                     p.omega[2]*p.omega[2]);
            lth += p.mass * p.cp * p.temp;
        }
        double gp[3], gke = 0, gth = 0;
        MPI_Allreduce(lp, gp, 3, MPI_DOUBLE, MPI_SUM, cart);
        MPI_Allreduce(&lke, &gke, 1, MPI_DOUBLE, MPI_SUM, cart);
        MPI_Allreduce(&lth, &gth, 1, MPI_DOUBLE, MPI_SUM, cart);
        if (rank == 0)
            std::fprintf(f,
                "[dsmc]   pp | N=%lld  |p|=%.3e kg m/s  KE=%.4e J  "
                "Eth=%.4e J  cum|imp|=%.3e N s  cumQ=%.3e J\n",
                static_cast<long long>(nactive),
                std::sqrt(gp[0]*gp[0] + gp[1]*gp[1] + gp[2]*gp[2]),
                gke, gth,
                std::sqrt(cum_imp[0]*cum_imp[0] +
                          cum_imp[1]*cum_imp[1] +
                          cum_imp[2]*cum_imp[2]),
                cum_heat);
    }
};

} // namespace dsmc::pp
