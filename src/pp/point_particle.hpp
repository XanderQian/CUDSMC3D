// pp/point_particle.hpp — host-side point-particle coupling system.
//
// Port of SPARTA `fix point/particle` (Shin et al. 2024 two-phase
// mean-field coupling) to our sorted-particle DSMC architecture:
//
//   * point particles are a small host-side population partitioned by
//     cell owner (they are NOT geometric bodies — gas never collides
//     with them; coupling is through correlations + feedback)
//   * every `every` steps the solver runs k_pp_cellstate on device,
//     gathers the states of cells containing owned particles here, then
//     couple() integrates them ballistically over dt_eff = every*dt
//     under gravity + drag (Singh et al. 2022 correlation or a
//     Cd(speed-ratio) table) with periodic/outflow/reflect boundaries
//     and specular bounces off immersed surfaces
//   * per-cell ledgers (force on gas, work/heat into the solid) go back
//     to device and k_pp_feedback applies the Eq.(14)–(21) update:
//     bulk shift du, peculiar-velocity rescale phi, erot rescale
//
// Ownership/migration uses the regular block decomposition (owner is
// computed analytically, exchange is a host Alltoallv — particle counts
// are small, so device residency is not worth it).
#pragma once

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/types.hpp"
#include "mesh/structured_grid.hpp"
#include "bc/boundary.hpp"
#include "gas/species.hpp"
#include "surf/analytic_body.hpp"
#include "surf/stl_mesh.hpp"
#include "pp/pp_types.hpp"

namespace dsmc::pp {

/// YAML knobs for `point_particles:`.
struct Config {
    bool        on        = false;
    std::string file;                  ///< particle list (see load())
    int         every     = 1;         ///< coupling cadence [steps]
    bool        feedback  = true;      ///< two-way momentum/energy feedback
    int         drag      = 1;         ///< 1 = Singh analytic, 0 = Cd table
    std::string drag_table;            ///< speed-ratio -> Cd lookup file
    double      fnum_s    = 1.0;       ///< real grains per point particle
    double      gravity[3]{};
    int         smooth    = 1;         ///< EMA window on cell state
    double      sigma     = 1.0;       ///< thermal accommodation coeff
    bool        surf      = true;      ///< specular bounce off bodies
    double      surf_e    = 1.0;       ///< restitution for surf bounces
    Index       max_pp    = 65536;     ///< device staging capacity
    std::string traj;                ///< CSV trajectory dump (root only)
    int         traj_every = 0;        ///< dump cadence (0 = off)
};

/// 1-D lookup table (speed ratio -> Cd etc.).
struct Table1D {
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

/// The host coupling system.  Owns this rank's share of the particle
/// population; positions/velocities are replicated nowhere — each rank
/// owns exactly the particles whose cell lies in its block.
class Sys {
public:
    Config              cfg{};
    std::vector<PointParticle> pts;
    // decomposition description (filled by init)
    double  glo[3]{}, ghi[3]{}, dx[3]{};
    Index   nglob[3]{}, nloc[3]{}, i0[3]{};
    int     dims[3]{};
    std::array<BCKind,6> bc{};
    MPI_Comm cart = MPI_COMM_WORLD;
    int     rank = 0, nranks = 1;
    const SurfTable*                  surf   = nullptr;
    const std::vector<surf::StlMesh>* meshes = nullptr;
    // species data cached for the Singh drag closure
    const SpeciesTable* gas = nullptr;
    double sp_muref[kMaxSpecies]{};
    // diagnostics (global sums, real units)
    double  cum_imp[3]{};             ///< applied interphase impulse [N s]
    double  cum_heat = 0.0;           ///< applied thermal/rot transfer [J]
    Index   nactive = 0;

private:
    Table1D drag_tbl_;
    double  ema_alpha_ = 1.0;
    std::unordered_map<int, CellState> ema_;   // keyed by local cell

    // --------------------------------------------------------- helpers --

    /// Owner rank of the global cell triple (block decomposition).
    int owner_of(const Index gix[3]) const {
        int cd[3];
        for (int d = 0; d < 3; ++d) {
            const Index base = nglob[d] / dims[d];
            const Index rem  = nglob[d] % dims[d];
            const Index thr  = rem * (base + 1);
            cd[d] = (gix[d] < thr) ? static_cast<int>(gix[d] / (base + 1))
                                   : static_cast<int>(rem + (gix[d] - thr)
                                                            / base);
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
            const bool per = bc[2*d] == BCKind::Periodic &&
                             bc[2*d+1] == BCKind::Periodic;
            if (!per) return false;
            const double L = ghi[d] - glo[d];
            x[d] -= std::floor((x[d] - glo[d]) / L) * L;
        }
        return true;
    }

    /// Level set at a world point for body b, host side (the body's SDF
    /// pointer is device memory after upload — Stl is evaluated through
    /// the host mesh instead).
    float level_host(const AnalyticBody& b, const double x[3]) const {
        const float xf[3] = {static_cast<float>(x[0]),
                             static_cast<float>(x[1]),
                             static_cast<float>(x[2])};
        float l[3];
        surf::to_local(b, xf, l);
        if (static_cast<SurfShape>(b.shape) == SurfShape::Stl)
            return (*meshes)[b.mesh].level(l);
        return l[0]*l[0]*b.inv_axes2[0] + l[1]*l[1]*b.inv_axes2[1] +
               l[2]*l[2]*b.inv_axes2[2] - 1.f;
    }

    void normal_host(const AnalyticBody& b, const double x[3],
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
    double singh_cd(const CellState& gs, double vr, double dp,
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

public:
    /// Load particle file + distribute to owning ranks.  Line format
    /// (SPARTA): id type x y z vx vy vz diameter temperature rho cp
    void init(const Config& c, const Grid& g,
              const std::array<int,3>& dm,
              const std::array<BCKind,6>& bk, MPI_Comm ct,
              const SurfTable& sf,
              const std::vector<surf::StlMesh>& ms,
              const SpeciesTable& gs) {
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
        }
        bc = bk;
        ema_alpha_ = 2.0 / (cfg.smooth + 1.0);

        if (cfg.drag == 0) drag_tbl_.load(cfg.drag_table, "drag");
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
            p.radius = 0.5 * d;
            p.mass   = rho * M_PI * d*d*d / 6.0;
            p.moment = 0.4 * p.mass * p.radius * p.radius;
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
    std::vector<int> needed_cells() const {
        std::vector<int> cells;
        for (const auto& p : pts)
            if (p.active && p.icell >= 0) cells.push_back(p.icell);
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()),
                    cells.end());
        return cells;
    }

    /// Integrate owned particles over dt_eff under the gathered cell
    /// states (cells/states parallel arrays from pp_gather), and return
    /// the per-cell feedback ledger (merged: one Deposit per cell).
    std::vector<Deposit> couple(double dt_eff,
                                const std::vector<int>& cells,
                                const std::vector<CellState>& states) {
        // instantaneous map + EMA fold
        std::unordered_map<int, int> cell_pos;
        for (std::size_t i = 0; i < cells.size(); ++i)
            cell_pos[cells[i]] = static_cast<int>(i);
        if (cfg.smooth > 1) {
            for (std::size_t i = 0; i < cells.size(); ++i) {
                const CellState& s = states[i];
                auto [it, fresh] = ema_.try_emplace(cells[i], s);
                if (fresh) continue;
                CellState& a = it->second;
                a.n = s.n;
                for (int d = 0; d < 3; ++d)
                    a.u[d] += ema_alpha_ * (s.u[d] - a.u[d]);
                a.temp += ema_alpha_*(s.temp - a.temp);
                a.rho  += ema_alpha_*(s.rho  - a.rho);
                a.mmean += ema_alpha_*(s.mmean - a.mmean);
                a.mu    += ema_alpha_*(s.mu    - a.mu);
                a.lambda += ema_alpha_*(s.lambda - a.lambda);
                a.rsp   += ema_alpha_*(s.rsp   - a.rsp);
                a.gamma_mix += ema_alpha_*(s.gamma_mix - a.gamma_mix);
                a.wmix  += ema_alpha_*(s.wmix  - a.wmix);
                a.prandtl += ema_alpha_*(s.prandtl - a.prandtl);
            }
        }
        const bool use_ema = cfg.smooth > 1;

        std::unordered_map<int, Deposit> ledger;
        const double tiny = 1e-14;

        for (auto& p : pts) {
            if (!p.active) continue;
            const int dep_cell = p.icell;   // deposit where force sampled
            const CellState* gs = nullptr;
            if (auto it = cell_pos.find(dep_cell);
                it != cell_pos.end()) {
                gs = use_ema ? &ema_[dep_cell] : &states[it->second];
            }
            double a[3] = {cfg.gravity[0], cfg.gravity[1], cfg.gravity[2]};
            double fgas[3] = {0, 0, 0};     // force ON THE GAS [N]
            double dvg[3] = {0, 0, 0};      // p's dv from gas force only
            if (gs && gs->n > 0 && gs->rho > 0 && gs->mmean > 0) {
                const double vr[3] = {p.v[0] - gs->u[0],
                                      p.v[1] - gs->u[1],
                                      p.v[2] - gs->u[2]};
                const double vmag = std::sqrt(vr[0]*vr[0] + vr[1]*vr[1] +
                                              vr[2]*vr[2]);
                const double vth = std::sqrt(2.0 * kBoltzmann * gs->temp /
                                             gs->mmean + 1e-30);
                const double sr = vmag / vth;
                const double ap = M_PI * p.radius * p.radius;
                const double cd = (cfg.drag == 1)
                    ? singh_cd(*gs, vmag, 2 * p.radius, p.temp)
                    : drag_tbl_.at(sr);
                const double fd = 0.5 * gs->rho * vmag * vmag * ap * cd;
                if (vmag > 0 && fd > 0) {
                    for (int d = 0; d < 3; ++d) {
                        fgas[d] = fd * vr[d] / vmag;   // drag pushes gas
                        a[d]   -= fgas[d] / p.mass;    // pp feels -f
                        dvg[d]  = -fgas[d] / p.mass;
                    }
                }
            }

            // --- ballistic walk over dt_eff: outflow kill, wall clamp,
            //     periodic wrap, specular surf bounce -------------------
            double trem = dt_eff, used = 0.0;
            const double v0[3] = {p.v[0], p.v[1], p.v[2]};
            int nbounce = 0;
            while (trem > tiny && p.active) {
                // earliest non-periodic face hit (outflow) or wall clamp
                double thit = trem + 1.0; int hface = -1;
                for (int d = 0; d < 3; ++d) {
                    const bool per = bc[2*d] == BCKind::Periodic &&
                                     bc[2*d+1] == BCKind::Periodic;
                    if (per) continue;
                    for (int side = 0; side < 2; ++side) {
                        const int face = 2*d + side;
                        if (bc[face] != BCKind::Outlet &&
                            bc[face] != BCKind::Inlet &&
                            !is_wall(bc[face])) continue;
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
                        // bisect the crossing on the straight chord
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
                        // accept only if still approaching at the hit;
                        // the normal is evaluated AT the crossing point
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
                    p.x[d] += p.v[d]*dt2 + 0.5*a[d]*dt2*dt2;
                    p.v[d] += a[d]*dt2;
                }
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
                    if (bc[hface] == BCKind::Outlet ||
                        bc[hface] == BCKind::Inlet) {
                        p.active = 0; break;
                    }
                    // wall: clamp to the face, kill the normal velocity
                    const int d = hface / 2, side = hface & 1;
                    p.x[d] = side ? ghi[d] - 1e-12 : glo[d] + 1e-12;
                    if (p.v[d] * (side ? 1 : -1) > 0) p.v[d] = 0;
                    continue;
                }
                break;   // free flight consumed the remaining time
            }

            // ledger: gas-force work on the particle + force on gas.
            // cum_imp tracks the applied interphase impulse (real N s,
            // fnum_s folded in here so the diagnostic is the total).
            if (used > 0 && dep_cell >= 0) {
                const double dv[3] = {dvg[0]*used, dvg[1]*used,
                                      dvg[2]*used};
                const double dke =
                    p.mass * (v0[0]*dv[0] + v0[1]*dv[1] + v0[2]*dv[2]) +
                    0.5 * p.mass * (dv[0]*dv[0] + dv[1]*dv[1] +
                                    dv[2]*dv[2]);
                Deposit& d = ledger[dep_cell];
                d.cell = dep_cell;
                const double frac = used / dt_eff;
                for (int k = 0; k < 3; ++k) {
                    d.f[k] += fgas[k] * frac;
                    cum_imp[k] -= cfg.fnum_s * fgas[k] * used;
                }
                d.dke += dke;
            }

            if (!p.active) continue;
            if (!wrap(p.x)) { p.active = 0; continue; }
            Index gix[3]; cell_triple(p.x, gix);
            Index lc[3];
            for (int d = 0; d < 3; ++d) lc[d] = gix[d] - i0[d];
            p.icell = static_cast<int>(
                lc[0] + nloc[0] * (lc[1] + nloc[1] * lc[2]));
        }

        std::vector<Deposit> out;
        out.reserve(ledger.size());
        for (auto& [c, d] : ledger) out.push_back(d);
        return out;
    }

    /// Re-home particles whose position crossed into another rank's
    /// block.  POD exchange via Alltoallv (population is small).
    void migrate() {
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
        pts.swap(keep);
        Index nl = static_cast<Index>(pts.size());
        MPI_Allreduce(&nl, &nactive, 1, MPI_INT32_T, MPI_SUM, cart);
    }

    /// Append all particles' state to a CSV on rank 0 (gatherv).
    void dump_traj(std::ofstream& os, int step, double t) const {
        const int nl = static_cast<int>(pts.size());
        const int sz = sizeof(PointParticle);
        std::vector<int> cnt(nranks), off(nranks);
        MPI_Gather(&nl, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, cart);
        int tot = 0;
        for (int r = 0; r < nranks; ++r) { off[r] = tot; tot += cnt[r]; }
        std::vector<PointParticle> all(tot);
        std::vector<int> cb(nranks), ob(nranks);
        for (int r = 0; r < nranks; ++r) { cb[r] = cnt[r]*sz; ob[r] = off[r]*sz; }
        MPI_Gatherv(pts.data(), nl*sz, MPI_BYTE,
                    all.data(), cb.data(), ob.data(), MPI_BYTE, 0, cart);
        if (rank != 0) return;
        for (const auto& p : all)
            os << step << ',' << t << ',' << p.id << ','
               << p.x[0] << ',' << p.x[1] << ',' << p.x[2] << ','
               << p.v[0] << ',' << p.v[1] << ',' << p.v[2] << ','
               << p.temp << '\n';
    }

    /// Per-coupling-step diagnostics line (call on root only).
    void print_diag(FILE* f) const {
        double lp[3] = {}, lke = 0;
        for (const auto& p : pts) {
            if (!p.active) continue;
            for (int d = 0; d < 3; ++d) lp[d] += p.mass * p.v[d];
            lke += 0.5 * p.mass * (p.v[0]*p.v[0] + p.v[1]*p.v[1] +
                                   p.v[2]*p.v[2]);
        }
        double gp[3], gke;
        MPI_Allreduce(lp, gp, 3, MPI_DOUBLE, MPI_SUM, cart);
        MPI_Allreduce(&lke, &gke, 1, MPI_DOUBLE, MPI_SUM, cart);
        if (rank == 0)
            std::fprintf(f,
                "[dsmc]   pp | N=%lld  |p|=%.3e kg m/s  KE=%.4e J  "
                "cum|imp|=%.3e N s\n",
                static_cast<long long>(nactive),
                std::sqrt(gp[0]*gp[0] + gp[1]*gp[1] + gp[2]*gp[2]),
                gke, std::sqrt(cum_imp[0]*cum_imp[0] +
                               cum_imp[1]*cum_imp[1] +
                               cum_imp[2]*cum_imp[2]));
    }
};

} // namespace dsmc::pp
