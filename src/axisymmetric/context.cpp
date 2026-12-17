#include "axisymmetric/context.hpp"
#include "cluster/output.hpp"
#include <algorithm>
#include <stdexcept>

namespace dsmc::axis {
namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
void upload(Buffers& buf, const std::vector<Source>& rows, cudaStream_t s) {
    buf.rate = rows.empty() ? 0. : rows.back().prefix;
    buf.rows = int(rows.size());
    if (!rows.empty())
        check(cudaMemcpyAsync(buf.sources, rows.data(), rows.size() * sizeof(Source),
                              cudaMemcpyHostToDevice, s));
    check(cudaStreamSynchronize(s));
}
double energy(const Moments& m) { return .5 * (m.mv2[0] + m.mv2[1] + m.mv2[2]) + m.er + m.ev; }
} // namespace

int Context::fill(const Config& cfg, const Grid& g, double fn, Particle* p,
                  cluster::Workspace& state, std::uint64_t seed, cudaStream_t s) {
    if (cfg.ic == "vacuum") return 0;
    std::vector<Source> rows;
    double total = 0;
    for (int j = 0; j < g.n_global[1]; ++j) {
        double lo = j * g.dx[1], hi = (j + 1) * g.dx[1];
        total +=
            cfg.n0 * g.n_local[0] * g.dx[0] * area(lo, hi) / (fn * weight(g, j, cfg.radial_weight));
        rows.push_back({lo, hi, total, -1});
    }
    if (!(std::round(total) <= state.cap))
        throw std::runtime_error("axisymmetric initial fill exceeds max_particles");
    int n = int(std::round(total));
    buf.gas[0] = {cfg.v0, cfg.t0, {}};
    std::copy_n(cfg.gas.cdf.begin(), cfg.gas.n, buf.gas[0].cdf);
    upload(buf, rows, s);
    inject(p, state.cur, 0, n, g, cfg.gas, cfg.axis, buf, seed, 0, s);
    return n;
}

void Context::setup(const Config& cfg, const Grid& g, double fn, cudaStream_t s) {
    volumes.resize(g.n_cells);
    weights.resize(g.n_cells);
    density.resize(g.n_cells);
    for (int c = 0; c < g.n_cells; ++c) {
        volumes[c] = volume(g, c, cfg.axis.nozzle);
        weights[c] = weight(g, c / g.n_local[0], cfg.radial_weight);
        density[c] = volumes[c] ? fn * weights[c] / volumes[c] : 0.;
    }
    check(cudaMemcpyAsync(buf.density, density.data(), density.size() * sizeof(double),
                          cudaMemcpyHostToDevice, s));
    check(cudaMemsetAsync(buf.sum, 0, g.n_cells * sizeof(Moments), s));

    std::vector<Source> rows;
    double total = 0.;
    for (int f = 0; f < 2; ++f) {
        if (!g.phys_face[f] || cfg.bc_kind[f] != BCKind::Inlet) continue;
        const auto& face = cfg.bc[f];
        const auto& port = cfg.axis.port[f];
        auto& res = buf.gas[f];
        res = {face.vel, face.T, {}};
        double flux = 0;
        for (int k = 0; k < cfg.gas.n; ++k) {
            double fraction = cfg.gas.cdf[k] - (k ? cfg.gas.cdf[k - 1] : 0.);
            flux += fraction *
                    inlet_flux(face.n_in, face.T, cfg.gas.sp[k].mass, -face_side(f) * face.vel[0]);
            res.cdf[k] = flux;
        }
        if (flux <= 0) continue;
        for (int k = 0; k < cfg.gas.n; ++k)
            res.cdf[k] /= flux;
        for (int j = 0; j < g.n_global[1]; ++j) {
            double lo = std::max(j * g.dx[1], port.lo);
            double hi = std::min((j + 1) * g.dx[1], port.hi);
            if (lo >= hi) continue;
            total += flux * cfg.dt * area(lo, hi) / (fn * weight(g, j, cfg.radial_weight));
            rows.push_back({lo, hi, total, f});
        }
    }
    upload(buf, rows, s);
}
int Context::emit(const Config& cfg, const Grid& g, Particle* p, cluster::Workspace& state,
                  int tail, std::uint64_t seed, int step, cudaStream_t s) {
    remainder += buf.rate;
    if (!(remainder < state.cap - tail + 1.))
        throw std::runtime_error("axisymmetric inlet exceeded max_particles");
    int n = int(remainder);
    remainder -= n;
    inject(p, state.cur, tail, n, g, cfg.gas, cfg.axis, buf, seed, step, s);
    return n;
}

void Context::diagnose(const Grid& g, const SpeciesTable& gas, double* h, cudaStream_t s) const {
    auto rows = cluster::download(buf.instant, g.n_cells, s);
    std::fill_n(h, 7, 0.);
    for (int i = 0; i < g.n_cells; ++i) {
        auto& m = rows[i];
        h[0] += weights[i] * m.n;
        for (int d = 0; d < 3; ++d)
            h[1 + d] += weights[i] * m.mv[d] / gas.mass_avg;
        h[4] += weights[i] * energy(m) / gas.mass_avg;
    }
}

void Context::output(const Config& cfg, const Grid& g, int step, int samples, CellAccum* accum,
                     cudaStream_t s) const {
    int nc = g.n_cells;
    auto rows = cluster::download(buf.sum, nc, s);
    auto cells = cluster::download(accum, nc, s);
    constexpr const char* names[] = {"number_density",
                                     "temperature_tr",
                                     "temperature_rot",
                                     "temperature_vib",
                                     "collisions",
                                     "energy_density",
                                     "T_x",
                                     "T_r",
                                     "T_theta"};
    std::vector<double> data(std::size(names) * nc), vel(3 * nc);
    std::vector<FieldOut> out;
    for (auto name : names)
        out.push_back({name, data.data() + out.size() * nc});
    fields(out);
    for (int i = 0; i < nc; ++i) {
        auto& m = rows[i];
        data[4 * nc + i] = cells[i].ncoll * density[i] * volumes[i];
        cells[i].ncoll = 0;
        if (!m.n) continue;
        double scale = density[i] / samples;
        data[i] = m.n * scale;
        data[2 * nc + i] = m.zr ? 2 * m.er / (kBoltzmann * m.zr) : 0;
        data[3 * nc + i] = m.zv ? 2 * m.ev / (kBoltzmann * m.zv) : 0;
        data[5 * nc + i] = energy(m) * scale;
        for (int d = 0; d < 3; ++d) {
            double u = m.mv[d] / m.mass;
            vel[3 * i + d] = u;
            double t = std::max(0., m.mv2[d] - u * m.mv[d]) / (kBoltzmann * m.n);
            data[(6 + d) * nc + i] = t;
            data[nc + i] += t / 3;
        }
    }
    write_step(MPI_COMM_WORLD, cfg.output_prefix, step, step * cfg.dt, g.n_global, g.i0, g.n_local,
               g.glo, g.dx, out, vel.data());
    check(cudaMemsetAsync(buf.sum, 0, nc * sizeof(Moments), s));
    check(cudaMemcpyAsync(accum, cells.data(), nc * sizeof(CellAccum), cudaMemcpyHostToDevice, s));
    check(cudaStreamSynchronize(s));
}
} // namespace dsmc::axis
