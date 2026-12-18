#pragma once
#include "axisymmetric/geometry.hpp"
#include "cluster/device.cuh"
#include "device/device_ops.cuh"

namespace dsmc::axis {
using cluster::Arrays;
using cluster::Velocity;

// Inclusive flux prefix. lo/hi bound r on x faces and x on the cylinder.
// Both stagnation ports share gas[0], including its flux-weighted species CDF.
enum SourceKind { Initial = -1, Stagnant = -2, Cylinder = 2 };
struct Source {
    double lo, hi, prefix;
    int face;
};
struct Reservoir {
    Vec<VReal, 3> drift;
    double T, cdf[kMaxSpecies];
};

struct Moments {
    double n, mass, er, ev, zr, zv;
    Velocity mv, mv2;
};
struct Buffers {
    double* density; // fn * W(j) / V_flow
    Source* sources;
    Reservoir gas[2];
    int rows;
    double rate;
    Moments *sum, *instant;
    void* scratch;
    std::size_t bytes;

    static std::size_t storage(int nc, int ny);
    static std::size_t scan_storage(int cap);
    void allocate(Arena&, int cap, int nc, int ny, bool side = false);
};

void inject(Particle*, Arrays, int tail, int count, Grid, SpeciesTable, Options, const Buffers&,
            std::uint64_t seed, int step, cudaStream_t, bool mixture = false);

// Consumes the per-rank particle array, writing only to its idle twin.
// send_idx is idle until migration, so it doubles as 64-bit scan space.
int move(Particle*&, Particle*&, cluster::Workspace&, int n, int fresh, Grid, Options, BCParams,
         std::array<BCKind, 6>, SpeciesTable, bool weighted, double dt, std::uint64_t seed,
         int step, int* send_idx, const Buffers&, cudaStream_t);

void collide(Particle*, Arrays, const DeviceScratch&, int nc, const double* density, SpeciesTable,
             bool vss, double dt, std::uint64_t seed, int step, cudaStream_t,
             bool subcells = false);
void sample(const Particle*, Arrays, const int* off, int nc, SpeciesTable, Moments*,
            bool accumulate, cudaStream_t);
} // namespace dsmc::axis
