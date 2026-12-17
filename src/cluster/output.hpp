#pragma once
#include "cluster/device.cuh"
#include "axisymmetric/context.hpp"
#include "io/hdf5_writer.hpp"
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

inline GlobalDiagnostics global_stats(const Workspace& ws, cudaStream_t stream) {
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

inline void diagnose(Workspace& ws, const int* off, int nc, double fn, double* h, bool root,
                     cudaStream_t stream, const axis::Context* rings = nullptr) {
    ws.measure(off, nc, false, stream);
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

inline void output(Workspace& ws, const float* frac, const Grid& grid, const std::string& prefix,
                   int step, double dt, double fn, int samples, int steps, cudaStream_t stream,
                   const axis::Context* rings = nullptr) {
    const int nc = grid.n_cells;
    const auto& m = ws.model;
    const int active = rings ? rings->cells : nc;
    auto rows = download(ws.samples, active, stream);
    auto volumes = rings ? std::vector<float>{} : download(frac, nc, stream);
    auto stats = global_stats(ws, stream);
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
                                     "energy_density"};
    std::vector<double> data(std::size(names) * nc), velocity(3 * nc);
    std::vector<FieldOut> fields;
    for (auto name : names) fields.push_back({name, data.data() + fields.size() * nc});
    if (rings) rings->fields(fields);
    std::vector<double> dimers, n_dimer;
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
        double total = z.mon + z.clusters;
        double bound = z.atoms - z.mon;
        double n = z.clusters ? bound / z.clusters : 0.;
        double factor = m.m1 / (3 * kBoltzmann);
        double t =
            total ? factor * std::max(0., z.all_v2 - z.momentum.norm2() / z.atoms) / total : 0.;
        double tg = z.mon ? factor * std::max(0., z.mono_v2 - z.mono_v.norm2() / z.mon) / z.mon : t;
        double tc = z.dof ? 2 * z.internal / (kBoltzmann * z.dof) : 0.;
        for (int d = 0; d < 3; ++d) velocity[3 * i + d] = z.atoms ? z.momentum[d] / z.atoms : 0.;
        int k = 0;
        auto store = [&](double value) { data[std::size_t(k++) * nc + i] = value; };
        store(total * density);
        store(t);
        store(0);
        store(0);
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
    }
    write_step(MPI_COMM_WORLD, prefix, step, step * dt, grid.n_global, grid.i0, grid.n_local,
               grid.glo, grid.dx, fields, velocity.data(), &stats);
    cudaMemsetAsync(ws.samples, 0, active * sizeof(Sample), stream);
}
} // namespace dsmc::cluster
