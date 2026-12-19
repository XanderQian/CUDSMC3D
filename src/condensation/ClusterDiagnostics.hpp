#pragma once
#include "condensation/ClusterDeviceState.cuh"
#include "axisymmetry/AxisymmetricDomain.hpp"
#include "io/ParallelHdf5Writer.hpp"
#include <algorithm>
#include <cstdio>
#include <vector>

namespace dsmc::cluster {

template <class T> inline std::vector<T> download(const T* src, int n, cudaStream_t stream) {
    if (!n) return {};
    std::vector<T> result(n);
    auto err = cudaMemcpyAsync(result.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return result;
}

inline GlobalDiagnostics global_stats(const ClusterSimulationState& ws, cudaStream_t stream) {
    GlobalDiagnostics g{};
    // Include retired slabs after load balancing. Counters are cumulative.
    for (auto& s : download(ws.stats, ws.cells, stream)) {
        g.max_rpdim = std::max(g.max_rpdim, s.peak);
        g.n_rpdim_clip += s.clips;
    }
    MPI_Allreduce(MPI_IN_PLACE, &g.max_rpdim, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &g.n_rpdim_clip, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    return g;
}

inline void diagnose(ClusterSimulationState& ws, const int* off, int nc, double fn, double* h, bool root,
                     cudaStream_t stream, const axis::AxisymmetricDomain* rings = nullptr,
                     const SimulationParticle* p = nullptr) {
    ws.measure(off, nc, false, stream, nullptr, p);
    std::fill_n(h, 7, 0.);
    double totals[3]{};
    int i = 0;
    for (const auto& z : download(ws.moments, nc, stream)) {
        const double w = rings ? rings->weights[rings->grid_cell(i++)] : 1.;
        h[0] += w * z.atoms;
        for (int d = 0; d < 3; ++d) h[d + 1] += w * z.momentum[d];
        h[4] += w * z.energy / ws.model.m1;
        totals[0] += w * z.mon;
        totals[1] += w * z.atoms;
        totals[2] += w * z.clusters;
    }
    MPI_Allreduce(MPI_IN_PLACE, totals, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    auto g = global_stats(ws, stream);
    if (root) {
        const double bound = totals[1] - totals[0];
        std::fprintf(stderr,
                     "[cluster] atoms=%.12g g=%.6g N_ave=%.6g "
                     "max_rpdim=%.8g n_rpdim_clip=%lld\n",
                     fn * totals[1], totals[1] ? bound / totals[1] : 0.,
                     totals[2] ? bound / totals[2] : 0., g.max_rpdim,
                     static_cast<long long>(g.n_rpdim_clip));
    }
}

// The Cartesian station axis passes through the transverse box centre.
// Clip a disk to that rectangle by removing the four circular segments.
inline double disk_area(const CartesianBlock& g, double r) {
    const double a = (g.ghi[1] - g.glo[1]) / 2, b = (g.ghi[2] - g.glo[2]) / 2;
    if (r >= std::hypot(a, b)) return 4 * a * b;
    auto segment = [r](double h) {
        return h >= r ? 0. : r * r * std::acos(h / r) - h * std::sqrt(r * r - h * h);
    };
    return pi * r * r - 2 * (segment(a) + segment(b));
}

inline double station_volume(const SimulationConfig& cfg, const CartesianBlock& grid, const SizeDistributionStation& st,
                             double lo, double hi) {
    const double a = std::max(grid.glo[0], st.x - st.dx / 2);
    const double b = std::min(grid.ghi[0], st.x + st.dx / 2);
    if (!cfg.axisymmetric)
        return (b - a) * std::max(0., disk_area(grid, hi) - disk_area(grid, lo));
    hi = std::min(hi, grid.ghi[1]);
    if (hi <= lo) return 0;
    if (!cfg.axis.nozzle.active()) return (b - a) * axis::area(lo, hi);
    return axis::sections(cfg.axis.nozzle, cfg.axis.reservoir_h(), a, b, lo, hi).total();
}

inline void collect_stations(ClusterSimulationState& ws, const SimulationConfig& cfg, const CartesianBlock& grid, double fn,
                             int samples, cudaStream_t stream, GlobalDiagnostics& stats) {
    const int count = csd_size(cfg.csd_stations);
    auto hist = download(ws.csd, count, stream);
    MPI_Allreduce(MPI_IN_PLACE, hist.data(), count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    int pos = 0;
    for (const auto& st : cfg.csd_stations) {
        SizeDistributionOutput row{st.name, st.x, st.dx, samples};
        for (int i = 0; i <= csd_bins; ++i) row.size_edges.push_back(csd_edge(i));
        for (int j = 0; j <= st.r_bins; ++j) row.radial_edges.push_back(st.r_max * j / st.r_bins);
        for (int j = 0; j < st.r_bins; ++j) {
            const double v = station_volume(cfg, grid, st, row.radial_edges[j], row.radial_edges[j + 1]);
            row.volume.push_back(v);
            const double density = v > 0 ? fn / (samples * v) : 0.;
            for (int k = 0; k < csd_bins; ++k) row.f.push_back(hist[pos++] * density);
        }
        stats.csd.push_back(std::move(row));
    }
}

inline void output(ClusterSimulationState& ws, const float* frac, const CartesianBlock& grid, const SimulationConfig& cfg,
                   int step, double fn, int samples, int steps, cudaStream_t stream,
                   const axis::AxisymmetricDomain* rings = nullptr) {
    const int nc = grid.n_cells;
    const double dt = cfg.dt;
    const auto& m = ws.model;
    const int active = rings ? rings->cells : nc;
    auto rows = download(ws.samples, active, stream);
    auto volumes = rings ? std::vector<float>{} : download(frac, nc, stream);
    auto stats = global_stats(ws, stream);
    if (ws.csd) collect_stations(ws, cfg, grid, fn, samples, stream, stats);
    constexpr const char* names[] = {"number_density",
                                     "temperature_tr",
                                     "temperature_rot",
                                     "temperature_vib",
                                     "collisions",
                                     "n_mon",
                                     "n_atom",
                                     "n_clu",
                                     "g",
                                     "N_ave",
                                     "R30",
                                     "T_gas",
                                     "T_clu",
                                     "nbin_1",
                                     "nbin_2",
                                     "nbin_3",
                                     "nbin_4",
                                     "nbin_5",
                                     "nbin_6",
                                     "nbin_7",
                                     "rnuc",
                                     "rstick",
                                     "revap",
                                     "rcoal",
                                     "energy_density",
                                     "rayleigh_m2",
                                     "rayleigh_clu_m2"};
    std::vector<double> data(std::size(names) * nc), velocity(3 * nc);
    std::vector<MacroscopicFieldView> fields;
    for (auto name : names) fields.push_back({name, data.data() + fields.size() * nc});
    if (rings) rings->fields(fields);
    std::vector<double> dimers, n_dimer, n_carrier;
    std::vector<CarrierGasMoments> carriers;
    if (ws.carriers) {
        carriers = download(ws.carriers, active, stream);
        n_carrier.resize(nc);
        fields.push_back({"n_carrier", n_carrier.data()});
        cudaMemsetAsync(ws.carriers, 0, active * sizeof(CarrierGasMoments), stream);
    }
    if (rings && rings->dimers) {
        dimers = download(rings->dimers, active, stream);
        n_dimer.resize(nc);
        fields.push_back({"n_dimer", n_dimer.data()});
        cudaMemsetAsync(rings->dimers, 0, active * sizeof(double), stream);
    }
    for (int index = 0; index < active; ++index) {
        int i = rings ? rings->grid_cell(index) : index;
        const auto& a = rows[index];
        const auto& z = a.sums;
        double scale = rings ? rings->density[i] : fn / (grid.cell_vol * std::max(1. / 64, double(volumes[i])));
        double density = scale / samples, rate = scale / (steps * dt);
        if (!dimers.empty()) n_dimer[i] = dimers[index] * density;
        const auto gas = ws.carriers ? carriers[index] : CarrierGasMoments{};
        if (ws.carriers) n_carrier[i] = gas.count_sum * density;
        const double mass = z.atoms + gas.mass_sum;
        const double mono_mass = z.mon + gas.mass_sum;
        const double monomers = z.mon + gas.count_sum;
        double total = monomers + z.clusters;
        double bound = z.atoms - z.mon;
        double n = z.clusters ? bound / z.clusters : 0.;
        double factor = m.m1 / (3 * kBoltzmann);
        double t =
            total ? factor * std::max(0., z.all_v2 - z.momentum.normSquared() / mass) / total : 0.;
        double tg = monomers ? factor * std::max(0., z.mono_v2 - z.mono_v.normSquared() / mono_mass) /
                                   monomers : t;
        double tc = z.dof ? 2 * z.internal / (kBoltzmann * z.dof) : 0.;
        for (int d = 0; d < 3; ++d) velocity[3 * i + d] = mass ? z.momentum[d] / mass : 0.;
        int k = 0;
        auto store = [&](double value) { data[std::size_t(k++) * nc + i] = value; };
        store(total * density);
        store(t);
        store(gas.zr ? 2 * gas.rot / (kBoltzmann * gas.zr) : 0.);
        store(gas.zv ? 2 * gas.vib / (kBoltzmann * gas.zv) : 0.);
        store(rings ? a.collisions * fn * rings->weights[i] : a.collisions);
        store(z.mon * density);
        store(z.atoms * density);
        store(z.clusters * density);
        store(z.atoms ? bound / z.atoms : 0.);
        store(n);
        store(m.r0 * std::cbrt(n));
        store(tg);
        store(tc);
        for (double v : z.hist) store(v * density);
        store(a.nuc * rate);
        store(a.stick * rate);
        store(a.evap * rate);
        store(a.coal * rate);
        store(z.energy * density);
        store((z.mon + a.clu_m2) * density);
        store(a.clu_m2 * density);
    }
    write_step(MPI_COMM_WORLD, cfg.output_prefix, step, step * dt, grid.n_global, grid.i0, grid.n_local,
               grid.glo, grid.dx, fields, velocity.data(), &stats);
    if (ws.csd) cudaMemsetAsync(ws.csd, 0, csd_size(cfg.csd_stations) * sizeof(double), stream);
    cudaMemsetAsync(ws.samples, 0, active * sizeof(ClusterDiagnosticSample), stream);
}
} // namespace dsmc::cluster
