#include "axisymmetry/AxisymmetricDomain.hpp"
#include "condensation/ClusterDiagnostics.hpp"
#include <algorithm>
#include <stdexcept>

namespace dsmc::axis {
namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
void upload(AxisymmetricBuffers& buf, const std::vector<InletSource>& rows, cudaStream_t s) {
    buf.rate = rows.empty() ? 0. : rows.back().prefix;
    buf.rows = int(rows.size());
    if (!rows.empty())
        check(cudaMemcpyAsync(buf.sources, rows.data(), rows.size() * sizeof(InletSource),
                              cudaMemcpyHostToDevice, s));
    check(cudaStreamSynchronize(s));
}
double energy(const AxisymmetricMoments& m) {
    return .5 * (m.mv2[0] + m.mv2[1] + m.mv2[2]) + m.er + m.ev;
}
} // namespace

std::size_t AxisymmetricDomain::storage(int nc, int ny, const SimulationConfig& cfg) {
    const bool compact = cfg.axis.interior(cfg.lo[0]);
    std::size_t bytes = AxisymmetricBuffers::storage(nc, ny);
    if (compact) {
        // One cylindrical source, forward/inverse maps and dimer count,
        // including up to four 256-byte Arena alignment gaps.
        bytes += sizeof(InletSource) + 4 * 256 + nc * sizeof(int);
        if (cfg.bal.on) bytes += nc * sizeof(int);
        if (cfg.cluster.on) bytes += nc * sizeof(double);
    }
    return bytes;
}
void AxisymmetricDomain::allocate(DeviceMemoryPool& arena, int cap, int nc, int ny, const SimulationConfig& cfg) {
    const bool compact = cfg.axis.interior(cfg.lo[0]);
    buf.allocate(arena, cap, nc, ny, compact);
    if (compact) {
        ids = arena.allocate<int>(nc);
        if (cfg.bal.on) roots = arena.allocate<int>(nc);
        if (cfg.cluster.on) dimers = arena.allocate<double>(nc);
    }
}

int AxisymmetricDomain::fill(const SimulationConfig& cfg, const CartesianBlock& g, double fn, SimulationParticle* p,
                  cluster::ClusterSimulationState& state, std::uint64_t seed, cudaStream_t s) {
    if (cfg.ic == "vacuum") return 0;
    std::vector<InletSource> rows;
    double total = 0;
    const auto& nozzle = cfg.axis.nozzle;
    const double h = cfg.axis.reservoir_h();
    const bool stagnant = cfg.ic == "reservoir";
    double end = stagnant ? std::min(g.hi[0], nozzle.start) : g.hi[0];
    if (end <= g.lo[0]) return 0;
    for (int j = 0; j < g.n_global[1]; ++j) {
        double lo = j * g.dx[1], hi = (j + 1) * g.dx[1];
        if (stagnant) hi = std::min(hi, h);
        if (lo >= hi) break;
        double count = cfg.axis.interior(g.glo[0])
                           ? cfg.n0 * sections(nozzle, h, g.lo[0], end, lo, hi).total()
                           : cfg.n0 * g.n_local[0] * g.dx[0] * area(lo, hi);
        if (count <= 0) continue;
        total += count / (fn * weight(g, j, cfg.radial_weight));
        rows.push_back({lo, hi, total, stagnant ? Stagnant : Initial});
    }
    if (!(std::round(total) <= state.cap))
        throw std::runtime_error("axisymmetric initial fill exceeds max_particles");
    int n = int(std::round(total));
    buf.gas[0] = {stagnant ? math::Vector<VReal, 3>{} : cfg.v0, cfg.t0, {}};
    std::copy_n(cfg.gas.cdf.begin(), cfg.gas.n, buf.gas[0].cdf);
    upload(buf, rows, s);
    inject(p, state.cur, 0, n, g, cfg.gas, cfg.axis, buf, seed, 0, s, state.carriers != nullptr);
    return n;
}

void AxisymmetricDomain::setup(const SimulationConfig& cfg, const CartesianBlock& g, double fn, cudaStream_t s) {
    volumes.resize(g.n_cells);
    weights.resize(g.n_cells);
    density.resize(g.n_cells);
    for (int c = 0; c < g.n_cells; ++c) {
        volumes[c] = volume(g, c, cfg.axis.nozzle, cfg.axis.reservoir_h());
        weights[c] = weight(g, c / g.n_local[0], cfg.radial_weight);
        density[c] = volumes[c] ? fn * weights[c] / volumes[c] : 0.;
    }
    cells = g.n_cells;
    std::vector<int> indices;
    std::vector<double> packed;
    if (ids) {
        indices.resize(g.n_cells, -1);
        grid_cells.clear();
        for (int c = 0; c < g.n_cells; ++c) {
            if (!volumes[c]) continue;
            indices[c] = int(grid_cells.size());
            grid_cells.push_back(c);
            packed.push_back(density[c]);
        }
        cells = int(grid_cells.size());
        check(cudaMemcpyAsync(ids, indices.data(), g.n_cells * sizeof(int), cudaMemcpyHostToDevice,
                              s));
        if (roots && cells)
            check(cudaMemcpyAsync(roots, grid_cells.data(), cells * sizeof(int),
                                  cudaMemcpyHostToDevice, s));
        if (dimers) check(cudaMemsetAsync(dimers, 0, cells * sizeof(double), s));
    }
    if (cells)
        check(cudaMemcpyAsync(buf.density, ids ? packed.data() : density.data(),
                              cells * sizeof(double), cudaMemcpyHostToDevice, s));
    check(cudaMemsetAsync(buf.sum, 0, cells * sizeof(AxisymmetricMoments), s));

    std::vector<InletSource> rows;
    double total = 0.;
    for (int f = 0; f < 2; ++f) {
        const double h = cfg.axis.reservoir_h();
        const double end = std::min(g.hi[0], cfg.axis.nozzle.start);
        const bool side = f == 0 && h > 0 && g.lo[0] < end;
        if ((!g.phys_face[f] && !side) || cfg.bc_kind[f] != BoundaryKind::Inlet) continue;
        const auto& face = cfg.bc[f];
        const auto& port = cfg.axis.port[f];
        auto& res = buf.gas[f];
        res = {face.vel, face.T, {}};
        double flux = 0;
        for (int k = 0; k < cfg.gas.n; ++k) {
            double fraction = cfg.gas.cdf[k] - (k ? cfg.gas.cdf[k - 1] : 0.);
            flux += fraction *
                    inlet_flux(face.n_in, face.T, cfg.gas.sp[k].mass, -faceSide(f) * face.vel[0]);
            res.cdf[k] = flux;
        }
        if (flux <= 0) continue;
        for (int k = 0; k < cfg.gas.n; ++k)
            res.cdf[k] /= flux;
        // A single uniform-x source per intersected rank is exactly the
        // sum over that rank's full and partial axial cells (constant W).
        if (side) {
            double w = weight(g, source_ring(g, h), cfg.radial_weight);
            total += flux * cfg.dt * (2 * pi * h * (end - g.lo[0])) / (fn * w);
            rows.push_back({g.lo[0], end, total, Cylinder});
        }
        if (!g.phys_face[f]) continue;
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
int AxisymmetricDomain::emit(const SimulationConfig& cfg, const CartesianBlock& g, SimulationParticle* p, cluster::ClusterSimulationState& state,
                  int tail, std::uint64_t seed, int step, cudaStream_t s) {
    remainder += buf.rate;
    if (!(remainder < state.cap - tail + 1.))
        throw std::runtime_error("axisymmetric inlet exceeded max_particles");
    int n = int(remainder);
    remainder -= n;
    inject(p, state.cur, tail, n, g, cfg.gas, cfg.axis, buf, seed, step, s, state.carriers != nullptr);
    return n;
}

void AxisymmetricDomain::diagnose(const CartesianBlock& g, const GasMixture& gas, double* h, cudaStream_t s) const {
    auto rows = cluster::download(buf.instant, cells, s);
    std::fill_n(h, 7, 0.);
    for (int k = 0; k < cells; ++k) {
        int i = grid_cell(k);
        auto& m = rows[k];
        h[0] += weights[i] * m.n;
        for (int d = 0; d < 3; ++d)
            h[1 + d] += weights[i] * m.mv[d] / gas.mass_avg;
        h[4] += weights[i] * energy(m) / gas.mass_avg;
    }
}

void AxisymmetricDomain::output(const SimulationConfig& cfg, const CartesianBlock& g, int step, int samples, CellSamplingAccumulator* accum,
                     cudaStream_t s) const {
    int nc = g.n_cells;
    auto rows = cluster::download(buf.sum, cells, s);
    auto counts = cluster::download(accum, cells, s);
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
    std::vector<MacroscopicFieldView> out;
    for (auto name : names)
        out.push_back({name, data.data() + out.size() * nc});
    fields(out);
    for (int k = 0; k < cells; ++k) {
        int i = grid_cell(k);
        auto& m = rows[k];
        data[4 * nc + i] = counts[k].ncoll * density[i] * volumes[i];
        counts[k].ncoll = 0;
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
    check(cudaMemsetAsync(buf.sum, 0, cells * sizeof(AxisymmetricMoments), s));
    if (cells)
        check(cudaMemcpyAsync(accum, counts.data(), cells * sizeof(CellSamplingAccumulator),
                              cudaMemcpyHostToDevice, s));
    check(cudaStreamSynchronize(s));
}
} // namespace dsmc::axis
