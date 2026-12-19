#pragma once
#include "axisymmetry/AxisymmetricDeviceState.cuh"
#include "io/SimulationConfig.hpp"
#include "io/ParallelHdf5Writer.hpp"
#include <vector>

namespace dsmc::axis {
// Host geometry is rebuilt only on partition changes. The same cell
// normalization is consumed by both collision paths and both writers.
struct AxisymmetricDomain {
    AxisymmetricBuffers buf{};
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

    static std::size_t storage(int nc, int ny, const SimulationConfig& cfg);
    void allocate(DeviceMemoryPool&, int cap, int nc, int ny, const SimulationConfig& cfg);

    void fields(std::vector<MacroscopicFieldView>& out) const {
        out.push_back({"cell_volume", volumes.data()});
        out.push_back({"radial_weight", weights.data()});
    }
    void setup(const SimulationConfig&, const CartesianBlock&, double fn, cudaStream_t);
    int fill(const SimulationConfig&, const CartesianBlock&, double fn, SimulationParticle*, cluster::ClusterSimulationState&,
             std::uint64_t seed, cudaStream_t);
    int emit(const SimulationConfig&, const CartesianBlock&, SimulationParticle*, cluster::ClusterSimulationState&, int tail,
             std::uint64_t seed, int step, cudaStream_t);
    void diagnose(const CartesianBlock&, const GasMixture&, double* h, cudaStream_t) const;
    void output(const SimulationConfig&, const CartesianBlock&, int step, int samples, CellSamplingAccumulator*, cudaStream_t) const;
};
} // namespace dsmc::axis
