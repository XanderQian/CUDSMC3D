#pragma once
#include "axisymmetry/AxisymmetricGeometry.hpp"
#include "condensation/ClusterDeviceState.cuh"
#include "cuda/GasDynamicsKernels.cuh"

namespace dsmc::axis {
using cluster::ClusterParticleFields;
using cluster::Velocity;

// Inclusive flux prefix. lo/hi bound r on x faces and x on the cylinder.
// Both stagnation ports share gas[0], including its flux-weighted species CDF.
enum SourceKind { Initial = -1, Stagnant = -2, Cylinder = 2 };
struct InletSource {
    double lo, hi, prefix;
    int face;
};
struct ReservoirRegion {
    math::Vector<VReal, 3> drift;
    double T, cdf[maxSpeciesCount];
};

struct AxisymmetricMoments {
    double n, mass, er, ev, zr, zv;
    Velocity mv, mv2;
};
struct AxisymmetricBuffers {
    double* density; // fn * W(j) / V_flow
    InletSource* sources;
    ReservoirRegion gas[2];
    int rows;
    double rate;
    AxisymmetricMoments *sum, *instant;
    void* scanTempStorage;
    std::size_t bytes;

    static std::size_t storage(int nc, int ny);
    static std::size_t scan_storage(int cap);
    void allocate(DeviceMemoryPool&, int cap, int nc, int ny, bool side = false);
};

void inject(SimulationParticle*, ClusterParticleFields, int tail, int count, CartesianBlock, GasMixture, AxisymmetricOptions, const AxisymmetricBuffers&,
            std::uint64_t seed, int step, cudaStream_t, bool mixture = false);

// Consumes the per-rank particle array, writing only to its idle twin.
// send_idx is idle until migration, so it doubles as 64-bit scan space.
int move(SimulationParticle*&, SimulationParticle*&, cluster::ClusterSimulationState&, int n, int fresh, CartesianBlock, AxisymmetricOptions, BoundaryParameters,
         std::array<BoundaryKind, 6>, GasMixture, bool weighted, double dt, std::uint64_t seed,
         int step, int* send_idx, const AxisymmetricBuffers&, cudaStream_t);

void collide(SimulationParticle*, ClusterParticleFields, const SimulationDeviceBuffers&, int nc, const double* density, GasMixture,
             bool vss, double dt, std::uint64_t seed, int step, cudaStream_t,
             bool subcells = false);
void sample(const SimulationParticle*, ClusterParticleFields, const int* off, int nc, GasMixture, AxisymmetricMoments*,
            bool accumulate, cudaStream_t);
} // namespace dsmc::axis
