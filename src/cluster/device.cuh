// Opt-in side arrays. Particle is still the native free-flight record.
// The authoritative FP64 velocity must survive every gather and exchange.
#pragma once
#include "cluster/model.hpp"
#include "cluster/csd.hpp"
#include "bc/boundary.hpp"
#include "particle/particle.hpp"
#include "core/arena.hpp"
#include "mesh/structured_grid.hpp"
#include <utility>

namespace dsmc::cluster {
struct State {
    Velocity v;
    double ceint, cwfac;
    Index csize, ctier;
};
struct Wire {
    Particle p;
    State state;
};
struct Arrays {
    Velocity* v;
    double *ceint, *cwfac;
    Index *csize, *ctier;
    DSMC_HD State get(int i) const { return {v[i], ceint[i], cwfac[i], csize[i], ctier[i]}; }
    DSMC_HD void put(int i, State q) const {
        v[i] = q.v;
        ceint[i] = q.ceint;
        cwfac[i] = q.cwfac;
        csize[i] = q.csize;
        ctier[i] = q.ctier;
    }
};
struct Counters {
    Count attempts, collisions, nuc, stick, diss, evap, coal, heat;
    Count clips, clones, kept, killed;
    double peak;
};
struct Moments {
    double mon, atoms, clusters, internal, dof, mono_v2, all_v2;
    Velocity mono_v, momentum;
    double hist[bins - 1];
    double energy;
};
// Allocated only for gas mixtures. Mass is in condensable monomer units.
struct CarrierMoments {
    double count, mass, count_sum, mass_sum, rot, vib, zr, zv;
};
struct Chemistry;
struct Sample {
    Moments sums;
    double nuc, stick, evap, coal, collisions, clu_m2;
};
struct Cell;
struct Product;
struct Table;
struct Regularization;
struct Control;
struct Plan;

// The current CSR range supplies the bin lists for a whole step. Products
// enter the next CSR in a single gather, including multiple RRK emissions.
struct Workspace {
    Arrays cur{}, alt{};
    int cap = 0, cells = 0;
    int *list = nullptr, *copies = nullptr, *next_off = nullptr;
    int *active = nullptr, *dense = nullptr, *mixed = nullptr;
    // Reference mode for ensemble comparisons. The default uses only
    // device-side decisions, including when the distribution changes.
    bool split_hot = true;
    Plan* plans = nullptr;
    double* time = nullptr;
    Cell* work = nullptr;
    Product* product = nullptr;
    Table* table = nullptr;
    Regularization* reg = nullptr;
    Control* control = nullptr;
    Counters* stats = nullptr;
    Sample* samples = nullptr;
    double* csd = nullptr;
    Moments* moments = nullptr;
    Chemistry* chemistry = nullptr;
    CarrierMoments* carriers = nullptr;
    Model model{};
    Rates rates{};
    void* temp = nullptr;
    std::size_t bytes = 0;

    static std::size_t per_slot();
    static std::size_t per_cell(bool mixture = false);
    static std::size_t fixed(int cap, int nc, const Model& m = {}, bool mixture = false);
    void allocate_transport(Arena&, int cap);
    void allocate(Arena&, const Model&, int cap, int nc, cudaStream_t, int csd_values = 0,
                  const SpeciesTable& gas = {});
    void reset(int nc, cudaStream_t);
    void init(const Particle*, int start, int n, cudaStream_t);
    void move_box(Particle*, int, const Grid&, const BCParams&, const std::array<BCKind, 6>&,
                  double dt, std::uint64_t seed, int step, cudaStream_t) const;
    void gather(const int* perm, int n, cudaStream_t);
    int compact(const Particle*, Particle*, int n, int* marks, int* pos, cudaStream_t);
    void pack(const Particle*, const int* idx, Particle* dest, int n, const Grid&, int axis,
              int side, cudaStream_t);
    void append(Particle*, int tail, const Particle* src, int n, cudaStream_t);
    // Updates both particle and CSR ping-pong pointers. No CPU round trip.
    void step(Particle*& p, Particle*& out, int*& off, int* count, int nc, const float* fraction,
              double fn_over_vol, double dt, std::uint64_t seed, int step, cudaStream_t,
              const double* cell_density = nullptr);
    int size(const int* off, int nc, cudaStream_t, int* slices = nullptr) const;
    void measure(const int* off, int nc, bool sample, cudaStream_t, double* dimers = nullptr,
                 const Particle* p = nullptr);
    void sample_csd(const std::vector<CsdStation>&, const Particle*, int n, const Grid&,
                    bool axial, bool weighted, cudaStream_t) const;
    void bath_state(int n, double* acc, cudaStream_t, const Particle* p = nullptr) const;
    void bath_scale(Particle*, int n, Velocity u, double factor, cudaStream_t) const;
    void accelerate(Particle*, int n, Velocity dv, cudaStream_t);
};
} // namespace dsmc::cluster
