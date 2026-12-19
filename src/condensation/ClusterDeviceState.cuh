// Opt-in side arrays. Particle is still the native free-flight record.
// The authoritative FP64 velocity must survive every gather and exchange.
#pragma once
#include "condensation/ClusterThermodynamics.hpp"
#include "condensation/SizeDistributionStation.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "particles/SimulationParticle.hpp"
#include "memory/DeviceMemoryPool.hpp"
#include "mesh/CartesianBlock.hpp"
#include <utility>

namespace dsmc::cluster {
struct ClusterParticleState {
    Velocity v;
    double ceint, cwfac;
    Index csize, ctier;
};
struct ClusterParticlePacket {
    SimulationParticle p;
    ClusterParticleState state;
};
struct ClusterParticleFields {
    Velocity* v;
    double *ceint, *cwfac;
    Index *csize, *ctier;
    DSMC_HD ClusterParticleState get(int i) const { return {v[i], ceint[i], cwfac[i], csize[i], ctier[i]}; }
    DSMC_HD void put(int i, ClusterParticleState q) const {
        v[i] = q.v;
        ceint[i] = q.ceint;
        cwfac[i] = q.cwfac;
        csize[i] = q.csize;
        ctier[i] = q.ctier;
    }
};
struct ClusterReactionCounters {
    Count attempts, collisions, nuc, stick, diss, evap, coal, heat;
    Count clips, clones, kept, killed;
    double peak;
};
struct ClusterCellMoments {
    double mon, atoms, clusters, internal, dof, mono_v2, all_v2;
    Velocity mono_v, momentum;
    double hist[bins - 1];
    double energy;
};
// Allocated only for gas mixtures. Mass is in condensable monomer units.
struct CarrierGasMoments {
    double count, mass, count_sum, mass_sum, rot, vib, zr, zv;
};
struct MixtureReactionChemistry;
struct ClusterDiagnosticSample {
    ClusterCellMoments sums;
    double nuc, stick, evap, coal, collisions, clu_m2;
};
struct ClusterCellBinState;
struct EmittedProductRecord;
struct KernelRateTable;
struct RegularizedNucleationTable;
struct KernelControlParameters;
struct HotCellPartitionPlan;

// The current CSR range supplies the bin lists for a whole step. Products
// enter the next CSR in a single gather, including multiple RRK emissions.
struct ClusterSimulationState {
    ClusterParticleFields cur{}, alt{};
    int cap = 0, cells = 0;
    int *list = nullptr, *copies = nullptr, *next_off = nullptr;
    int *active = nullptr, *dense = nullptr, *mixed = nullptr;
    // Reference mode for ensemble comparisons. The default uses only
    // device-side decisions, including when the distribution changes.
    bool split_hot = true;
    HotCellPartitionPlan* plans = nullptr;
    double* time = nullptr;
    ClusterCellBinState* work = nullptr;
    EmittedProductRecord* product = nullptr;
    KernelRateTable* table = nullptr;
    RegularizedNucleationTable* reg = nullptr;
    KernelControlParameters* control = nullptr;
    ClusterReactionCounters* stats = nullptr;
    ClusterDiagnosticSample* samples = nullptr;
    double* csd = nullptr;
    ClusterCellMoments* moments = nullptr;
    MixtureReactionChemistry* chemistry = nullptr;
    CarrierGasMoments* carriers = nullptr;
    ClusterPhysicsModel model{};
    ClusterReactionRates rates{};
    void* temp = nullptr;
    std::size_t bytes = 0;

    static std::size_t per_slot();
    static std::size_t per_cell(bool mixture = false);
    static std::size_t fixed(int cap, int nc, const ClusterPhysicsModel& m = {}, bool mixture = false);
    void allocate_transport(DeviceMemoryPool&, int cap);
    void allocate(DeviceMemoryPool&, const ClusterPhysicsModel&, int cap, int nc, cudaStream_t, int csd_values = 0,
                  const GasMixture& gas = {});
    void reset(int nc, cudaStream_t);
    void init(const SimulationParticle*, int start, int n, cudaStream_t);
    void move_box(SimulationParticle*, int, const CartesianBlock&, const BoundaryParameters&, const std::array<BoundaryKind, 6>&,
                  double dt, std::uint64_t seed, int step, cudaStream_t) const;
    void gather(const int* perm, int n, cudaStream_t);
    int compact(const SimulationParticle*, SimulationParticle*, int n, int* marks, int* pos, cudaStream_t);
    void pack(const SimulationParticle*, const int* idx, SimulationParticle* dest, int n, const CartesianBlock&, int axis,
              int side, cudaStream_t);
    void append(SimulationParticle*, int tail, const SimulationParticle* src, int n, cudaStream_t);
    // Updates both particle and CSR ping-pong pointers. No CPU round trip.
    void step(SimulationParticle*& p, SimulationParticle*& out, int*& off, int* count, int nc, const float* fraction,
              double fn_over_vol, double dt, std::uint64_t seed, int step, cudaStream_t,
              const double* cell_density = nullptr);
    int size(const int* off, int nc, cudaStream_t, int* slices = nullptr) const;
    void measure(const int* off, int nc, bool sample, cudaStream_t, double* dimers = nullptr,
                 const SimulationParticle* p = nullptr);
    void sample_csd(const std::vector<SizeDistributionStation>&, const SimulationParticle*, int n, const CartesianBlock&,
                    bool axial, bool weighted, cudaStream_t) const;
    void bath_state(int n, double* acc, cudaStream_t, const SimulationParticle* p = nullptr) const;
    void bath_scale(SimulationParticle*, int n, Velocity u, double factor, cudaStream_t) const;
    void accelerate(SimulationParticle*, int n, Velocity dv, cudaStream_t);
};
} // namespace dsmc::cluster
