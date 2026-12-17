#pragma once
#include "axisymmetric/device.cuh"
#include "io/config.hpp"
#include "io/hdf5_writer.hpp"
#include <vector>

namespace dsmc::axis {
// Host geometry is rebuilt only on partition changes. The same cell
// normalization is consumed by both collision paths and both writers.
struct Context {
    Buffers buf{};
    std::vector<double> volumes, weights, density;
    double remainder = 0;

    // Dense CSR indices for open cells only. The physical grid and MPI
    // slabs stay rectangular. Expand back to x-fastest order only for I/O.
    int cells = 0;
    int* ids = nullptr;       // grid cell -> CSR index
    int* roots = nullptr;     // inverse for GPU balancing
    double* dimers = nullptr; // exact size-2 count, independent of tier
    std::vector<int> grid_cells;
    int grid_cell(int k) const { return ids ? grid_cells[k] : k; }

    static std::size_t storage(int nc, int ny, const Config& cfg);
    void allocate(Arena&, int cap, int nc, int ny, const Config& cfg);

    void fields(std::vector<FieldOut>& out) const {
        out.push_back({"cell_volume", volumes.data()});
        out.push_back({"radial_weight", weights.data()});
    }
    void setup(const Config&, const Grid&, double fn, cudaStream_t);
    int fill(const Config&, const Grid&, double fn, Particle*, cluster::Workspace&,
             std::uint64_t seed, cudaStream_t);
    int emit(const Config&, const Grid&, Particle*, cluster::Workspace&, int tail,
             std::uint64_t seed, int step, cudaStream_t);
    void diagnose(const Grid&, const SpeciesTable&, double* h, cudaStream_t) const;
    void output(const Config&, const Grid&, int step, int samples, CellAccum*, cudaStream_t) const;
};
} // namespace dsmc::axis
