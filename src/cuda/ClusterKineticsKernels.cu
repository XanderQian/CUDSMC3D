#include "condensation/ClusterDeviceState.cuh"
#include "condensation/ReversibleClusterKinetics.cuh"
#include "condensation/NucleationNormalization.hpp"
#include "axisymmetry/AxisymmetricGeometry.hpp"
#include <cub/cub.cuh>
#include <vector>
#include <stdexcept>

namespace dsmc::cluster {

constexpr int block = 128, warp = 32, chunk = 8;
constexpr unsigned mask = 0xffffffff;
constexpr int nt = 2049;
struct KernelRateTable {
    double diss, cut;
};
struct EmittedProductRecord {
    Velocity v;
    double eint;
    int source, size, prev;
};
// With n >= hot_min there are at most floor(cap / hot_min) plans
// and sum(floor(n / grain)) <= floor(cap / grain) partial records.
// Legacy cells already have warp NTC above 128 monomers. The
// single-thread extended path benefits from splitting much earlier.
constexpr int hot_min = 512, legacy_min = 1536, grain = 128, min_bath = 8;
struct HotCellPartitionPlan {
    int cell, begin, parts;
    int draws[pairs]; // full-cell budget, or -1 if handled by the parent
};
struct ClusterCellBinState {
    double major[pairs], temp;
    int count[bins], start, stride;
    int draws; // monomer attempts, reused for product offset after reduction
    int born, delta, tail, available;
    double third_body, factor;
    union {
        double diss;     // original dimer LUT
        double carriers; // opt-in kinetics counts live spectators
    };
    double formation;
    int pitch, plan; // bin-list step and plan index (-1 for unsplit)
    int sequence;    // stable across different GPU reservation orders
};
struct KernelControlParameters {
    int active, dense, mixed, extra, hot, slices;
    int error;
};

namespace {
int blocks(int n) {
    return (n + block - 1) / block;
}
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
__device__ int tid() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}
__device__ int lane() {
    return threadIdx.x % warp;
}
__device__ double sum(double x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(mask, x, i);
    return x;
}
__device__ int prefix(int x) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        int y = __shfl_up_sync(mask, x, i);
        if (lane() >= i) x += y;
    }
    return x;
}
__device__ void mirror(SimulationParticle& p, Velocity v) {
    for (int d = 0; d < 3; ++d) p.v[d] = float(v[d]);
}

template<bool mixture>
__global__ void initialize(ClusterParticleFields a, const SimulationParticle* p, int start, int n) {
    int j = tid();
    if (j >= n) return;
    int i = start + j;
    auto v = p[i].v;
    double e = mixture ? double(p[i].e_rot) + p[i].e_vib : 0.;
    a.put(i, {{v[0], v[1], v[2]}, e, 1, 1, 0});
}
__global__ void gather_state(ClusterParticleFields a, ClusterParticleFields b, const int* perm, int n) {
    int i = tid();
    if (i < n) b.put(i, a.get(perm[i]));
}
__global__ void mark(const SimulationParticle* p, int* marks, int n) {
    int i = tid();
    if (i < n) marks[i] = !p[i].flag;
}
__global__ void compact_state(ClusterParticleFields a, ClusterParticleFields b, const SimulationParticle* p, SimulationParticle* out,
                              const int* marks, const int* pos, int n) {
    int i = tid();
    if (i >= n) return;
    if (marks[i]) {
        int j = pos[i];
        b.put(j, a.get(i));
        out[j] = p[i];
    }
}
__global__ void pack_state(ClusterParticleFields a, const SimulationParticle* p, const int* idx, ClusterParticlePacket* dest, int n, CartesianBlock g,
                           int axis, int side) {
    int i = tid();
    if (i >= n) return;
    auto q = p[idx[i]];
    q.flag = 0;
    if (g.wrap_face[2 * axis + side]) {
        float L = float(g.ghi[axis] - g.glo[axis]), lo = float(g.glo[axis]);
        float rel = q.x[axis] - lo;
        q.x[axis] = lo + rel - L * floorf(rel / L);
    }
    dest[i] = {q, a.get(idx[i])};
}
__global__ void unpack(ClusterParticleFields a, SimulationParticle* p, int tail, const ClusterParticlePacket* src, int n) {
    int i = tid();
    if (i >= n) return;
    p[tail + i] = src[i].p;
    a.put(tail + i, src[i].state);
}
// The thermal bath acts only on monomers, like SPARTA's cluster thermostat.
// Sum the first two monomer velocity moments, then use the same global
// factor on every rank. No changes to binding or internal reservoirs.
template<bool mixture>
__global__ void bath_sum(ClusterParticleFields a, int n, double* acc, const SimulationParticle* p, const MixtureReactionChemistry* chem) {
    int i = tid();
    bool mon = i < n && a.csize[i] == 1;
    Velocity v = mon ? a.v[i] : Velocity{};
    double mass = 1.;
    if constexpr (mixture) {
        mass = mon ? chem->sp[p[i].species].mass / chem->m.m1 : 0.;
        double total = sum(mass);
        if (!lane() && total) atomicAdd(acc + 5, total);
    }
    double number = sum(mon), v2 = sum(mass * v.normSquared());
    v *= mass;
    for (int d = 0; d < 3; ++d) v[d] = sum(v[d]);
    if (!lane() && number) {
        atomicAdd(acc, number);
        for (int d = 0; d < 3; ++d) atomicAdd(acc + d + 1, v[d]);
        atomicAdd(acc + 4, v2);
    }
}
__global__ void bath_apply(ClusterParticleFields a, SimulationParticle* p, int n, Velocity u, double factor) {
    int i = tid();
    if (i >= n || a.csize[i] != 1) return;
    a.v[i] = u + (a.v[i] - u) * factor;
    mirror(p[i], a.v[i]);
}

__global__ void kick(ClusterParticleFields a, SimulationParticle* p, int n, Velocity dv) {
    int i = tid();
    if (i >= n) return;
    a.v[i] += dv;
    mirror(p[i], a.v[i]);
}

// Plane-only domains need no quadrics, image tables or STL scratch.
// FP64 flight and exact periodic folding for undecomposed axes. At a
// rank boundary leave the coordinate outside for mark_axis / pack_state.
template<bool mixture>
__global__ void flight(ClusterParticleFields a, SimulationParticle* p, int n, CartesianBlock g, BoundaryParameters bc,
                       const __grid_constant__ std::array<BoundaryKind, 6> kinds, double dt, double m1,
                       double alpha, std::uint64_t seed, int step, const MixtureReactionChemistry* chem) {
    int i = tid();
    if (i >= n || p[i].flag) return;
    Velocity x{p[i].x[0], p[i].x[1], p[i].x[2]}, v = a.v[i];
    int size = a.csize[i];
    math::Pcg32Generator rng;
    bool seeded = false;
    for (int bounce = 0; bounce < 8; ++bounce) {
        double time = dt;
        int f = -1;
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            int face = 2 * d + (v[d] > 0);
            if (g.phys_face[face] && v[d] != 0.) {
                double t = ((v[d] > 0 ? g.hi[d] : g.lo[d]) - x[d]) / v[d];
                if (t >= 0 && t <= time) {
                    f = face;
                    time = t;
                }
            }
        }
        if (f < 0) break;
        x += v * time;
        dt -= time;
        BoundaryKind kind = kinds[f];
        if (kind == BoundaryKind::Inlet || kind == BoundaryKind::Outlet) {
            p[i].flag = deadFlag();
            return;
        }
        if (!seeded && kind != BoundaryKind::WallSpecular) {
            rng.seed(seed, i, 0xBEEF + std::uint64_t(step));
            seeded = true;
        }
        int axis = f / 2;
        if (kind == BoundaryKind::WallDiffuse ||
            (kind == BoundaryKind::WallMixed && rng.uniform() < bc.alpha[f])) {
            double mass = mixture ? chem->sp[p[i].species].mass : m1;
            const double scale = sqrt(2 * kBoltzmann * bc.T[f] / (size * mass));
            double u = (rng.nextUInt32() + .5) * 0x1p-32;
            double vn = -faceSide(f) * scale * sqrt(-log(u));
            double vt = scale * sqrt(-log((rng.nextUInt32() + .5) * 0x1p-32)), sn, cs;
            sincospi((rng.nextUInt32() + .5) * 0x1p-31, &sn, &cs);
#pragma unroll
            for (int d = 0; d < 3; ++d)
                v[d] = bc.vel[f][d] + (axis == d ? vn : axis == (d + 1) % 3 ? vt * sn : vt * cs);
            if (size > 1) a.ceint[i] = sampleWallInternalEnergy(rng, size, a.ceint[i], bc.T[f], alpha);
            else if constexpr (mixture)
                a.ceint[i] = sampleThermalModes(p[i], chem->sp[p[i].species], rng, bc.T[f]);
        } else {
#pragma unroll
            for (int d = 0; d < 3; ++d)
                if (axis == d) v[d] = -v[d];
        }
    }
    x += v * dt;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        if (g.wrap_face[2 * d] && g.wrap_face[2 * d + 1]) {
            double L = g.ghi[d] - g.glo[d];
            x[d] -= L * floor((x[d] - g.glo[d]) / L);
            if (float(x[d]) >= float(g.ghi[d])) x[d] = g.glo[d];
        }
        // Avoid rounding an in-domain position onto an absorbing high face.
        float pos = float(x[d]);
        if (g.phys_face[2 * d + 1] && pos >= float(g.hi[d]) && x[d] <= g.hi[d])
            pos = nextafterf(float(g.hi[d]), float(g.lo[d]));
        p[i].x[d] = pos;
    }
    a.v[i] = v;
    mirror(p[i], v);
}

struct ClusterStepParameters {
    ClusterParticleFields a;
    const int* off;
    union {
        const float* frac;
        const double* cell_density;
    };
    ClusterCellBinState* cells;
    KernelControlParameters* ctrl;
    EmittedProductRecord* products;
    int *list, *copies, *active, *dense, *mixed;
    double* time;
    ClusterReactionCounters* stats;
    ClusterDiagnosticSample* samples;
    const KernelRateTable* table;
    MonatomicClusterParameters m;
    ClusterReactionRates rates;
    double density, dt;
    std::uint64_t seed;
    int step, nc, capacity_cells, cap;
    HotCellPartitionPlan* plans;

    __device__ int slots() const { return capacity_cells + cap / grain; }
    __device__ int stream(int c) const { return c < nc ? c : cells[c].sequence; }

    __device__ int index(const ClusterCellBinState& w, int b, int k) const {
        return list[w.start + size_t(b) * w.stride + k * w.pitch];
    }
    __device__ void kill(ClusterCellBinState& w, int i) const {
        a.csize[i] = 0;
        --w.delta;
    }
    // One writer per reacting cell or slice. The first eight products have reserved
    // slots. Allocate overflow in chunks, never an atomic per particle.
    __device__ void add(ClusterCellBinState& w, int i, Velocity v, int size = 1, double e = 0) const {
        int j = w.born++;
        if (j % chunk == 0) {
            int prev = w.tail;
            w.tail = j ? slots() * chunk + atomicAdd(&ctrl->extra, chunk) : int(&w - cells) * chunk;
            if (w.tail >= slots() * chunk + cap) {
                atomicExch(&ctrl->error, 1);
                w.tail = prev;
                --w.born;
                return;
            }
            products[w.tail].prev = prev;
        }
        auto& q = products[w.tail + j % chunk];
        q.v = v;
        q.eint = e;
        q.source = i;
        q.size = size;
        ++w.delta;
    }
};

__device__ int budget(const ClusterStepParameters& s, ClusterCellBinState& w, int a, int b, double major, math::Pcg32Generator& r) {
    double pairs = a == b ? .5 * w.count[a] * (w.count[a] - 1) : double(w.count[a]) * w.count[b];
    double x = pairs * s.m.weight(a) * w.factor * major;
    if (!(x >= 0 && x <= 2147483646.)) {
        atomicExch(&s.ctrl->error, 2);
        return 0;
    }
    return int(x + r.uniformOpen());
}

// One warp per CSR range. Each lane owns one bin count in a register.
// Only nonempty cells enter subsequent passes, including isolated clusters.
template <bool rings, NucleationKernel kernel, bool extended = false>
__global__ void prepare(const ClusterStepParameters s, const RegularizedNucleationTable* reg, const MixtureReactionChemistry* chem,
                        const SimulationParticle* p) {
    int c = tid() / warp, l = lane();
    if (c >= s.nc) return;
    int first = s.off[c], n = s.off[c + 1] - first;
    if (n == 0) return;
    ClusterCellBinState& w = s.cells[c];
    double total = 0, mass = 0, v2 = 0, carriers = 0;
    Velocity mv{};
    int count = 0;
    for (int j = 0; j < n; j += warp) {
        int i = first + j + l, b = -1;
        if (j + l < n) {
            b = s.a.ctier[i];
            double weight = s.a.cwfac[i], wm = weight * s.a.csize[i];
            if constexpr (extended) {
                int sp = p[i].species;
                if (sp != chem->m.condensable_species) {
                    wm *= chem->sp[sp].mass / s.m.m1;
                    carriers += weight;
                }
            }
            Velocity v = s.a.v[i];
            total += weight;
            mass += wm;
            mv += v * wm;
            v2 += wm * v.normSquared();
            if (b) s.time[i] = 0;
        }
        unsigned group = __match_any_sync(mask, b);
        int base = __shfl_sync(mask, count, b < 0 ? 0 : b);
        if (b >= 0) {
            int k = base + __popc(group & ((1u << l) - 1));
            s.list[size_t(first) * bins + size_t(b) * n + k] = i;
        }
// Histogram of this warp tile, including tiers with zero weight
// change (their size bins still have distinct majorants).
#pragma unroll
        for (int k = 0; k < bins; ++k) {
            unsigned hits = __ballot_sync(mask, b == k);
            if (l == k) count += __popc(hits);
        }
    }
    if (l < bins) w.count[l] = count;
    if constexpr (extended) carriers = sum(carriers);
    double atoms = sum(mass), norm = sum(total);
    double thermal = sum(v2);
    for (int d = 0; d < 3; ++d) {
        double p = sum(mv[d]);
        thermal -= p * p / atoms;
    }
    __syncwarp();
    if (l != 0) return;
    double temp = s.m.m1 * thermal / (3 * kBoltzmann * norm);
    if (temp > 0 && n > 1) w.temp = w.temp > 0 ? w.temp + s.m.ema_alpha * (temp - w.temp) : temp;
    double idx = fmin(double(nt - 1), fmax(0., (log2(fmax(w.temp, 1.e-6)) + 12) * 64));
    int k = min(nt - 2, int(idx));
    KernelRateTable a = s.table[k], b = s.table[k + 1];
    if constexpr (extended) w.carriers = carriers;
    else w.diss = a.diss + (idx - k) * (b.diss - a.diss);
    const double t = fmax(w.temp, 0x1p-12);
    if constexpr (kernel == NucleationKernel::Cutoff)
        w.formation = cutoff_rate(s.m, t);
    else if constexpr (kernel == NucleationKernel::Regularized)
        w.formation = reg->rate(s.m, t);
    else
        w.formation = a.cut + (idx - k) * (b.cut - a.cut);
    w.start = first * bins;
    w.stride = n;
    w.pitch = 1;
    w.plan = -1;
    w.available = count;
    w.delta = w.born = w.tail = 0;
    // One density unit per unit-tier simulator. Every pair budget gets
    // this factor exactly once. norm already includes the tier weights.
    if constexpr (rings) {
        w.third_body = s.cell_density[c] * norm;
        w.factor = s.cell_density[c] * s.dt;
    } else {
        const double unit = s.density / fmax(1. / 64, s.frac ? s.frac[c] : 1.);
        // Preserve the original Cartesian monomer bath for legacy TCE.
        w.third_body = unit * (kernel == NucleationKernel::Tce ? count : norm);
        w.factor = unit * s.dt;
    }
    s.active[atomicAdd(&s.ctrl->active, 1)] = c;
    if (count < n) s.mixed[atomicAdd(&s.ctrl->mixed, 1)] = c;
    if (s.plans && n >= (extended ? hot_min : legacy_min)) {
        const int parts = n / grain;
        w.plan = atomicAdd(&s.ctrl->hot, 1);
        auto& plan = s.plans[w.plan];
        plan.cell = c;
        plan.parts = parts;
        plan.begin = s.capacity_cells + atomicAdd(&s.ctrl->slices, parts);
        w.draws = 0;
        // A cluster-dominated cell can still have a tiny monomer bin.
        // Keep it intact if a slice could run out of third bodies.
        if (count >= min_bath * parts || count < 2) return;
    }
    if constexpr (extended) return;
    math::Pcg32Generator rng{}; rng.seed(s.seed, c, 16ULL * (s.step) + (0));
    if (!w.major[0]) w.major[0] = 2.5 * s.m.mean11(fmax(1., w.temp));
    w.draws = budget(s, w, 0, 0, w.major[0], rng);
    if (w.draws >= 64 && count >= 128) s.dense[atomicAdd(&s.ctrl->dense, 1)] = c;
}

struct CollisionTrial {
    double er, raw;
    bool accepted, form;
};
template <NucleationKernel kernel>
__device__ CollisionTrial trial(const ClusterStepParameters& s, const ClusterCellBinState& w, int i, int j, double& maxrate, math::Pcg32Generator& r) {
    if (!s.a.csize[i] || !s.a.csize[j]) return {};
    double cr2 = (s.a.v[i] - s.a.v[j]).normSquared();
    double rate = s.rates.rate11(s.m, cr2);
    maxrate = fmax(maxrate, rate);
    if (r.uniformOpen() * maxrate >= rate) return {};
    double er = .25 * s.m.m1 * cr2;
    double raw = s.rates.probability<kernel>(s.m, er, w.third_body, w.formation) / s.m.weight(1);
    return {er, raw, true, r.bernoulli(raw)};
}
__device__ void elastic11(ClusterParticleFields a, int i, int j, math::Pcg32Generator& r) {
    Velocity vi = a.v[i], vj = a.v[j], cm = (vi + vj) * .5;
    Velocity u = r.sampleUnitDirection() * (.5 * sqrt((vi - vj).normSquared()));
    a.v[i] = cm + u;
    a.v[j] = cm - u;
}

// Only equal-weight, distinct monomers can act as the third body.
// One common Bernoulli draw gates both removals and the recoil of M.
template<NucleationKernel kernel>
__device__ void nucleate(const ClusterStepParameters& s, int c, int i, int j, double er, math::Pcg32Generator& r) {
    ClusterCellBinState& w = s.cells[c];
    if (w.available < 3) {
        elastic11(s.a, i, j, r);
        return;
    }
    const Velocity v12 = (s.a.v[i] + s.a.v[j]) * .5;
    auto candidate = [&]() {
        int k;
        do {
            k = s.index(w, 0, r.uniformIndex(w.count[0]));
        } while (k == i || k == j || !s.a.csize[k]);
        return k;
    };
    int k = candidate();
    if constexpr (kernel != NucleationKernel::Tce) {
        // Condition the spectator on the reverse channel. In units of D2,
        // u = spectator energy, z = er/D2 + u. Dissociation's flux is
        // proportional to (z+1/3) h(z+1) exp(-z D2/kT). Its Beta(2,2)
        // split gives u (er/D2)/z^3. Divide by the Maxwell spectator
        // density sqrt(u) exp(-u D2/kT) at fixed er. Weighted reservoir
        // sampling chooses a spectator without vetoing the formation.
        const double d = s.m.D2();
        constexpr int proposals = 8;
        double sum = 0;
        for (int h = 0; h < proposals; ++h) {
            const int l = h ? candidate() : k;
            const double u = s.m.m1 * (v12 - s.a.v[l]).normSquared() / (3 * d);
            const double z = er / d + u;
            const double weight =
                sqrt(u) * (z + 1. / 3) / (z * z * z) * pow(z / (1 + z), s.m.diss_gamma);
            sum += weight;
            if (r.uniformOpen() * sum < weight) k = l;
        }
    }
    Velocity vk = s.a.v[k];
    Velocity cm = (v12 * 2. + vk) / 3.;
    double total = er + s.m.D2() + s.m.m1 * (v12 - vk).normSquared() / 3;
    double eint = r.sampleBoundEnergy(total, s.m.D2());
    Velocity u = r.sampleUnitDirection() * sqrt((total - eint) / (3 * s.m.m1));
    double weight = s.m.weight(1);
    if (r.bernoulli(weight)) {
        s.kill(w, i);
        s.kill(w, j);
        w.available -= 2;
        s.a.v[k] = cm - u * 2.;
    }
    s.add(w, i, cm + u, 2, eint);
    ++s.stats[c].nuc;
    s.samples[c].nuc += weight;
}
__device__ void tally(ClusterReactionCounters& stats, int draws, int coll, int clips, double peak) {
    stats.attempts += draws;
    stats.collisions += coll;
    stats.clips += clips;
    stats.peak = fmax(stats.peak, peak);
}
template<NucleationKernel kernel> __global__ void monomers(const ClusterStepParameters s) {
    for (int job = tid(); job < s.ctrl->active; job += blockDim.x * gridDim.x) {
        int c = s.active[job];
        ClusterCellBinState& w = s.cells[c];
        int n = w.count[0];
        if (!w.draws || (w.draws >= 64 && n >= 128)) continue;
        math::Pcg32Generator r{}; r.seed(s.seed, c, 16ULL * (s.step) + (1));
        double major = w.major[0], peak = 0;
        int coll = 0, clips = 0;
        for (int h = 0; h < w.draws; ++h) {
            int x = r.uniformIndex(n), y = r.uniformIndex(n - 1);
            int i = s.index(w, 0, x), j = s.index(w, 0, y + (y >= x));
            CollisionTrial t = trial<kernel>(s, w, i, j, major, r);
            if (!t.accepted) continue;
            ++coll;
            clips += t.raw > 1;
            peak = fmax(peak, t.raw);
            if (t.form)
                nucleate<kernel>(s, c, i, j, t.er, r);
            else
                elastic11(s.a, i, j, r);
        }
        w.major[0] = major;
        tally(s.stats[c], w.draws, coll, clips, peak);
        s.samples[c].collisions += coll;
    }
}

template<class Material>
__device__ void advance(const ClusterStepParameters& s, int c, int i, double until, math::Pcg32Generator& r, const Material& m) {
    int n = s.a.csize[i];
    if (!s.m.evaporation || n < 2 || s.time[i] >= until) return;
    double dt = until - s.time[i];
    s.time[i] = until;
    double e = s.a.ceint[i], weight = s.a.cwfac[i];
    Velocity v = s.a.v[i];
    int start = n;
    while (n >= 2) {
        double rate = m.evap_rate(n, e);
        if (!(rate > 0)) break;
        dt += log(r.uniformOpen()) / rate;
        if (dt <= 0) break;
        double available = e - m.removal(n);
        double tr;
        if constexpr (std::is_same_v<Material, ClusterPhysicsModel>) {
            // The last RRK loss can return a cluster to the reversible
            // small-size chain. Its internal mode must be bound on entry.
            const double h = .5 * zeta(n - 1);
            tr = n - 1 == m.three_body_max_size
                     ? available - r.sampleBoundBetaMode(available, m.removal(n - 1), h)
                     : available * r.sampleBeta2(h);
        } else {
            tr = available * (n == 2 ? 1. : r.sampleBeta2(.5 * zeta(n - 1)));
        }
        Velocity u = r.sampleUnitDirection() * sqrt(2 * tr / (s.m.m1 * n * (n - 1)));
        if (r.bernoulli(weight)) s.add(s.cells[c], i, v - u * double(n - 1));
        v += u;
        e = available - tr;
        --n;
    }
    if (n != start) {
        s.a.v[i] = v;
        s.a.ceint[i] = e;
        s.a.csize[i] = n;
        s.stats[c].evap += start - n;
        s.samples[c].evap += (start - n) * weight;
    }
}

// i is the heavier statistical partner. The lighter partner is always
// updated. The conditional expectation of the heavy impulse is eta times
// its physical value, including dissociation and coalescence.
template <bool mixed>
__device__ void react(const ClusterStepParameters& s, int c, int i, int j, int a, int b, double er, bool diss,
                      math::Pcg32Generator& r) {
    ClusterCellBinState& w = s.cells[c];
    double weight = s.a.cwfac[j], eta = weight / s.a.cwfac[i];
    Velocity cm = (s.a.v[i] * double(a) + s.a.v[j] * double(b)) / double(a + b);
    double e = s.a.ceint[j];
    if (mixed && diss) {
        double pool = er + e - s.m.D2();
        if (r.bernoulli(eta)) {
            double tr = r.sampleBeta2(2) * pool;
            Velocity u = r.sampleUnitDirection() * sqrt(tr / (3 * s.m.m1));
            Velocity dv = r.sampleUnitDirection() * sqrt((pool - tr) / s.m.m1);
            s.a.v[i] = cm - u * 2.;
            s.add(w, j, cm + u + dv);
            s.add(w, j, cm + u - dv);
        }
        s.kill(w, j);
        ++s.stats[c].diss;
        return;
    }
    const bool merge =
        mixed ? r.bernoulli(s.m.stick(b, er))
              : s.m.coalescence && (!s.m.max_size || a + b <= s.m.max_size) && r.bernoulli(s.m.Pcoal);
    if (merge) {
        s.a.v[j] = cm;
        s.a.ceint[j] = e + s.a.ceint[i] + er + s.m.release(a, b);
        s.a.csize[j] = a + b;
        if (r.bernoulli(eta)) s.kill(w, i);
        if constexpr (mixed) {
            ++s.stats[c].stick;
            s.samples[c].stick += weight;
        } else {
            ++s.stats[c].coal;
            s.samples[c].coal += weight;
        }
        return;
    }
    if (mixed && s.m.heat_transfer && r.bernoulli(1 / s.m.Zc)) {
        ++s.stats[c].heat;
        double pool = er + e;
        // Only the fully nonreactive equipartition experiment has
        // unbounded dimer modes. Reactive dimers stay below threshold.
        if (b == 2 && (s.m.dimer_dissoc || s.m.nucleation || s.m.evaporation)) {
            e = r.sampleBoundEnergy(pool, s.m.D2());
            er = pool - e;
        } else {
            er = pool * r.sampleBeta2(.5 * zeta(b));
            e = pool - er;
        }
        s.a.ceint[j] = e;
    }
    Velocity u = r.sampleUnitDirection() * sqrt(2 * er / (s.m.m1 * a * b * (a + b)));
    s.a.v[j] = cm + u * double(a);
    if (r.bernoulli(eta)) s.a.v[i] = cm - u * double(b);
}

__device__ double initial_extended(const ClusterStepParameters& s, const ClusterCellBinState& w, const ClusterPhysicsModel& m, int x, int y) {
    const double t = fmax(1., w.temp);
    const int key = pair(x, y), ny = w.count[y];
    int a = lower(x), b = lower(y);
    double speed = sqrt(8 * kBoltzmann * t * (1. / a + 1. / b) / (pi * m.m1));
    double estimate = b == 1 ? m.mean11(t) : speed * m.geometric(a, b);
    // Dissociation has an energetic tail even on the first step
    // a bin is occupied. Include its thermal scale in the budget.
    if (!x && y && b <= m.three_body_max_size && m.dimer_dissoc) {
        double kd = 0;
        int last = -1;
        for (int k = 0; k < ny; ++k) {
            int g = s.a.csize[s.index(w, y, k)];
            if (g == last) continue;
            last = g;
            if (g >= 2 && g <= m.three_body_max_size) {
                double kc = m.kc(g, t, m.phase_state);
                kd = fmax(kd, m.kappa(g) * kc * (g == 2 ? 6 : 24));
            }
        }
        estimate += m.kr(t) * kd;
    }
    // A rare low-energy TCE pair can dominate a whole cell's
    // budget long after the pair has reacted. Forget that peak
    // faster than the thermal tail of persistent cluster bins.
    const bool singular =
        !y && m.nucleation_kernel == NucleationKernel::Tce && m.kr_b > -1.5 && m.kr_b < 0;
    double major = fmax(4 * estimate, (singular ? .5 : .998) * w.major[key]);
    return major;
}
__device__ double initial_pair(const ClusterStepParameters& s, const ClusterCellBinState& w, int x, int y) {
    const int key = pair(x, y);
    double major = w.major[key];
    if (!major) {
        int a = lower(x), b = lower(y);
        double g = sqrt(8 * kBoltzmann * fmax(1., w.temp) * (1. / a + 1. / b) / (pi * s.m.m1));
        major = 4 * g * s.m.geometric(a, b);
    }
    return major;
}

// Generate Fisher-Yates swaps by position. Commit only a disjoint prefix of
// each warp tile. Recomputing a deferred swap with the same position
// key is essential: drawing a different partner would bias the shuffle.
__device__ void shuffle_bin(int* list, int n, std::uint64_t seed, int base, int step) {
    const int l = lane();
    for (int end = n; end > 1;) {
        int x = end - 1 - l;
        math::Pcg32Generator rng{}; rng.seed(seed, base + x, 16ULL * (step) + (8));
        unsigned range = max(1, x + 1);
        unsigned bits = rng.nextUInt32();
        // Multiply-high with rejection (unbiased even for non-powers of two).
        if (bits * range < range)
            while (bits * range < -range % range) bits = rng.nextUInt32();
        int y = __umulhi(bits, range);
        unsigned same = __match_any_sync(mask, y);
        bool stop = x <= 0 || (same & ((1u << l) - 1)) || (y >= end - warp && x != y);
        unsigned stops = __ballot_sync(mask, stop);
        int take = stops ? max(1, __ffs(stops) - 1) : warp;
        if (l < take) {
            int tmp = list[x];
            list[x] = list[y];
            list[y] = tmp;
        }
        __syncwarp();
        end -= take;
    }
}

__device__ int portion(int n, int rank, int parts) {
    return n / parts + (rank < n % parts);
}

// Preserve the physical cell volume, thermal state and NTC envelope.
// A slice owns positions rank + parts*k in each shuffled bin. Sparse
// pairs retain the full list or use a narrower group in sparse_bath.
template<bool extended>
__global__ void partition(const ClusterStepParameters s, const MixtureReactionChemistry* chem, const SimulationParticle* p) {
    for (int job = tid() / warp; job < s.ctrl->hot; job += gridDim.x * (block / warp)) {
        HotCellPartitionPlan& plan = s.plans[job];
        const int l = lane(), c = plan.cell, parts = plan.parts;
        ClusterCellBinState& w = s.cells[c];
        int base = s.off[c];
        for (int b = 0; b < bins; ++b) {
            int n = w.count[b];
            if (n) shuffle_bin(s.list + w.start + b * w.stride, n, s.seed, base, s.step);
            base += n;
        }
        for (int key = l; key < pairs; key += warp) {
            int x = 0, y = key;
            while (y >= bins) y -= bins - ++x;
            plan.draws[key] = -1;
            if (w.count[x] < (x == 0 ? min_bath : 1 + (x == y)) * parts ||
                w.count[y] < (extended && !x ? 1 : parts))
                continue;
            double major;
            if constexpr (extended)
                major = initial_extended(s, w, chem->m, x, y);
            else if (key)
                major = initial_pair(s, w, x, y);
            else
                major = w.major[0] ? w.major[0] : 2.5 * s.m.mean11(fmax(1., w.temp));
            w.major[key] = major;
            math::Pcg32Generator r{}; r.seed(s.seed, c * pairs + key, 16ULL * (s.step) + (9));
            plan.draws[key] = budget(s, w, x, y, major, r);
        }
        __syncwarp();
        for (int rank = l; rank < parts; rank += warp) {
            const int u = plan.begin + rank;
            ClusterCellBinState& a = s.cells[u];
            a.pitch = parts;
            a.start = w.start + rank;
            a.stride = w.stride;
            a.sequence = s.off[c] + rank;
            a.plan = job;
            a.draws = portion(max(0, plan.draws[0]), rank, parts);
            a.temp = w.temp;
            a.factor = w.factor;
            a.formation = w.formation;
            a.third_body = w.third_body;
            a.delta = a.born = a.tail = 0;
            for (int b = 0; b < bins; ++b) a.count[b] = portion(w.count[b], rank, parts);
            a.available = a.count[0];
            if constexpr (extended) {
                int nc = 0;
                if (w.carriers)
                    for (int j = 0; j < a.available; ++j)
                        nc += p[s.index(a, 0, j)].species != chem->m.condensable_species;
                a.carriers = nc;
            } else
                a.diss = w.diss;
            a.major[0] = w.major[0];
            if constexpr (extended)
                for (int y = 1; y < bins; ++y)
                    if (w.count[y] < parts) a.major[y] = w.major[y];
            s.stats[u] = {};
            auto& z = s.samples[u];
            z.nuc = z.stick = z.coal = z.evap = z.collisions = 0;
        }
    }
}

// Stride the full candidate timeline. Restarting the RRK clock at the
// midpoint in every one-draw slice changes the evaporation competition.
struct CellReactionProposals {
    double major;
    int total, first = 0, stride = 1;

    template<bool partial> __device__ bool begin(const ClusterStepParameters& s, int c, int key) {
        const int id = s.cells[c].plan;
        if constexpr (!partial) return id < 0 || s.plans[id].draws[key] < 0;
        const auto& plan = s.plans[id];
        total = plan.draws[key];
        if (total < 0) return false;
        major = s.cells[plan.cell].major[key];
        first = c - plan.begin;
        stride = plan.parts;
        return true;
    }
    __device__ int count() const { return portion(total, first, stride); }
    __device__ double time(double dt, int k) const {
        return dt * (first + stride * k + .5) / total;
    }
};

template<bool mixed, bool rings, bool partial> __device__ void pair_pass(const ClusterStepParameters& s, int c) {
    ClusterCellBinState& w = s.cells[c];
    math::Pcg32Generator r{}; r.seed(s.seed, s.stream(c), 16ULL * s.step + ((mixed ? 3 : 4) + (partial ? 8 : 0)));
    int coll = 0;
    double weighted = 0;
    // Fixed bin membership and proposal counts. Tombstones reject, new
    // products join the lists at the next step. Advance each selected
    // cluster's own Poisson clock before computing the collision energy.
#pragma unroll 1
    for (int x = mixed ? 0 : 1; x < (mixed ? 1 : bins); ++x) {
        int nx = w.count[x];
        if (!nx) continue;
#pragma unroll 1
        for (int y = mixed ? 1 : x; y < bins; ++y) {
            int ny = w.count[y];
            if (ny < 1 + (x == y)) continue;
            int key = pair(x, y);
            CellReactionProposals trials;
            if (!trials.begin<partial>(s, c, key)) continue;
            if constexpr (!partial) {
                trials.major = initial_pair(s, w, x, y);
                trials.total = budget(s, w, x, y, trials.major, r);
            }
            const int local = trials.count();
            double major = trials.major;
            s.stats[c].attempts += local;
            for (int k = 0; k < local; ++k) {
                int u = r.uniformIndex(nx), v = r.uniformIndex(ny - (x == y));
                int i = s.index(w, x, u), j = s.index(w, y, v + (x == y && v >= u));
                if (!s.a.csize[i] || !s.a.csize[j]) continue;
                double t = trials.time(s.dt, k);
                if constexpr (!mixed) advance(s, c, i, t, r, s.m);
                advance(s, c, j, t, r, s.m);
                int a = mixed ? 1 : s.a.csize[i], b = s.a.csize[j];
                if ((!mixed && a < 2) || b < 2) continue;
                double cr2 = (s.a.v[i] - s.a.v[j]).normSquared();
                double rate = s.m.geometric(a, b) * sqrt(cr2);
                double er = .5 * s.m.m1 * a * b / (a + b) * cr2;
                // Keep the geometric rate for the competing channels.
                // When kd exceeds it, only the excess dissociation rate
                // needs extra proposals. No Pd clipping or LB gating.
                double kd =
                    mixed && b == 2 ? rate * w.diss * s.m.diss_shape(er + s.a.ceint[j]) : 0.;
                double envelope = fmax(rate, kd);
                major = fmax(major, envelope);
                double test = r.uniformOpen() * major;
                if (test >= envelope) continue;
                ++coll;
                // The candidate budget uses the heavier tier. Each
                // accepted event represents the lighter partner's count.
                if constexpr (rings) weighted += s.a.cwfac[j];
                react<mixed>(s, c, i, j, a, b, er, test < kd, r);
            }
            w.major[key] = major;
        }
    }
    s.stats[c].collisions += coll;
    s.samples[c].collisions += rings ? weighted : double(coll);
}

template<bool rings, bool partial> __global__ void collisions(const ClusterStepParameters s) {
    for (int job = tid(); job < (partial ? s.ctrl->slices : s.ctrl->mixed);
         job += blockDim.x * gridDim.x) {
        int c = partial ? s.capacity_cells + job : s.mixed[job];
        pair_pass<true, rings, partial>(s, c);
        pair_pass<false, rings, partial>(s, c);
    }
}

// Extended kinetics has exclusive access to its slice, including the
// spectator and both mode mirrors. Indices refer to the frozen CSR.
struct CellReactionState {
    const ClusterStepParameters& s;
    SimulationParticle* p;
    const MixtureReactionChemistry& chem;
    int c;
    ClusterCellBinState& w;
    math::Pcg32Generator& r;

    // An explicit count of live monomers excludes consumed reactants.
    // The same efficiency multiplies the reverse rate against this species.
    __device__ double eligible(int b) const {
        return w.available - w.carriers - 1 - (b == 1) + chem.m.carrier_efficiency * w.carriers;
    }
    // Conditional on the selected condensable pair, each remaining
    // monomer is in this slice with probability (local-excl)/(full-excl).
    // Invert that sampling fraction only for the forward density. The
    // actual spectator selection always uses live, local candidates.
    __device__ double bath(int b) const {
        double n = eligible(b);
        if (w.pitch == 1 || n <= 0) return n;
        int exclude = 1 + (b == 1);
        int full = s.cells[s.plans[w.plan].cell].count[0];
        return n * (full - exclude) / (w.count[0] - exclude);
    }
    __device__ int spectator(int i, int j, int b) const {
        const ClusterPhysicsModel& m = chem.m;
        const double carriers = m.carrier_efficiency * w.carriers;
        const bool want_carrier = r.uniformOpen() * eligible(b) < carriers;
        // Rejection is fast in a well populated cell. Bound it for a
        // trace component and finish with a uniform reservoir draw.
        auto valid = [&](int k) {
            return k != i && k != j && s.a.csize[k] &&
                   (p[k].species != m.condensable_species) == want_carrier;
        };
        for (int h = 0; h < 8; ++h) {
            int k = s.index(w, 0, r.uniformIndex(w.count[0]));
            if (valid(k)) return k;
        }
        int choice = -1, count = 0;
        for (int h = 0; h < w.count[0]; ++h) {
            int k = s.index(w, 0, h);
            if (valid(k) && !r.uniformIndex(++count)) choice = k;
        }
        return choice;
    }

    __device__ void form(int i, int j, int b, double er, Velocity pair_cm) const {
        const ClusterPhysicsModel& m = chem.m;
        const int k = spectator(i, j, b);
        if (k < 0) return;
        const int g = b + 1;
        const auto& third = chem.sp[p[k].species];
        const double mg = g * m.m1, mk = third.mass;
        Velocity cm = centerOfMass(pair_cm, mg, s.a.v[k], mk);
        double outer = .5 * (mg * mk / (mg + mk)) * (pair_cm - s.a.v[k]).normSquared();
        InternalEnergyModes modes(third, p[k], s.a.ceint[k]);
        modes.exchange(r, third, outer, 1.5, true);
        const double d = m.removal(g);
        const double pool = er + s.a.ceint[j] + d + outer;
        const double e = r.sampleBoundBetaMode(pool, d, .5 * zeta(g));
        TwoBodyRecoil v(r, cm, mg, mk, pool - e);
        const double weight = m.weight(bin(g));
        // One correlated roulette for all heavier partners. At unit
        // weight every partner is updated in every reaction.
        const double u = r.uniformOpen();
        if (u < weight) {
            s.kill(w, i);
            --w.available;
            s.a.v[k] = v.second;
            modes.store(p[k], s.a.ceint[k]);
        }
        if (u < weight / s.a.cwfac[j]) {
            s.kill(w, j);
            if (b == 1) --w.available;
        }
        s.add(w, j, v.first, g, e);
        ++s.stats[c].nuc;
        s.samples[c].nuc += weight;
    }

    __device__ void dissociate(int i, int j, int g, Velocity cm, TripletSplitEnergies split) const {
        const ClusterPhysicsModel& m = chem.m;
        const auto& third = chem.sp[p[i].species];
        InternalEnergyModes modes(third, p[i], s.a.ceint[i]);
        modes.exchange(r, third, split.spectator, 1.5, true);
        TwoBodyRecoil outer(r, cm, g * m.m1, third.mass, split.spectator);
        TwoBodyRecoil inner(r, outer.first, (g - 1) * m.m1, m.m1, split.pair);
        const double u = r.uniformOpen(), weight = s.a.cwfac[j];
        if (u < weight) {
            s.a.v[i] = outer.second;
            modes.store(p[i], s.a.ceint[i]);
            s.add(w, j, inner.second);
        }
        if (u < weight / m.weight(bin(g - 1)))
            s.add(w, j, inner.first, g - 1, split.parent);
        s.kill(w, j);
        ++s.stats[c].diss;
    }

    __device__ void binary(int i, int j, int a, int b, double ma, double mb, double er,
                           Velocity cm) const {
        const auto& m = chem.m;
        const bool mon = a == 1;
        double weight = s.a.cwfac[j], eta = weight / s.a.cwfac[i];
        if (b > 1 && (mon ? p[i].species == m.condensable_species && r.bernoulli(m.stick(b, er))
                          : m.coalescence && a + b > m.three_body_max_size &&
                            (!m.max_size || a + b <= m.max_size) && r.bernoulli(m.Pcoal))) {
            s.a.v[j] = cm;
            s.a.ceint[j] += s.a.ceint[i] + er + m.release(a, b);
            s.a.csize[j] = a + b;
            if (r.bernoulli(eta)) {
                s.kill(w, i);
                if (mon) --w.available;
            }
            if (mon) {
                ++s.stats[c].stick;
                s.samples[c].stick += weight;
            } else {
                ++s.stats[c].coal;
                s.samples[c].coal += weight;
            }
            return;
        }
        bool update_i = r.bernoulli(eta);
        if (mon) {
            const auto& sp = chem.sp[p[i].species];
            InternalEnergyModes im(sp, p[i], s.a.ceint[i]);
            if (b == 1) {
                const auto& other = chem.sp[p[j].species];
                double shape = 2.5 - .5 * (sp.omega + other.omega);
                InternalEnergyModes jm(other, p[j], s.a.ceint[j]);
                im.exchange(r, sp, er, shape);
                jm.exchange(r, other, er, shape);
                jm.store(p[j], s.a.ceint[j]);
            } else if (m.heat_transfer && r.bernoulli(1 / m.Zc)) {
                ++s.stats[c].heat;
                im.exchange(r, sp, er, 2.);
                double pool = er + s.a.ceint[j], h = .5 * zeta(b);
                bool bound = b <= m.three_body_max_size &&
                             (m.nucleation || m.dimer_dissoc || m.evaporation);
                double e = bound ? r.sampleBoundBetaMode(pool, m.removal(b), h) : pool * (1 - r.sampleBeta2(h));
                er = pool - e;
                s.a.ceint[j] = e;
            }
            if (update_i) im.store(p[i], s.a.ceint[i]);
        }
        TwoBodyRecoil v(r, cm, ma, mb, er);
        if (update_i) s.a.v[i] = v.first;
        s.a.v[j] = v.second;
    }

    __device__ void encounter(int i, int j, double time, double& major, bool rings) const {
        const ClusterPhysicsModel& m = chem.m;
        if (!s.a.csize[i] || !s.a.csize[j]) return;
        if (s.a.ctier[i]) advance(s, c, i, time, r, m);
        if (s.a.ctier[j]) advance(s, c, j, time, r, m);
        const int a = s.a.csize[i], b = s.a.csize[j];
        const int si = p[i].species, sj = p[j].species;
        const double ma = a * chem.sp[si].mass, mb = b * chem.sp[sj].mass;
        const double cr2 = (s.a.v[i] - s.a.v[j]).normSquared();
        const double er = .5 * (ma * mb / (ma + mb)) * cr2;
        const double radius = (a == 1 ? .5 * chem.sp[si].d_ref : m.radius(a)) +
                              (b == 1 ? .5 * chem.sp[sj].d_ref : m.radius(b));
        const double binary_rate = b == 1 ? chem.rate(si, sj, cr2) : pi * radius * radius * sqrt(cr2);
        double kf = 0, kd = 0;
        TripletSplitEnergies split{};
        if (a == 1 && b < m.three_body_max_size && m.nucleation &&
            (!m.max_size || b < m.max_size) && si == m.condensable_species &&
            sj == m.condensable_species && eligible(b) > 0) {
            // Map the pair energy to the AA kernel. Maxwell E has the
            // same Gamma(3/2) law for all reduced masses. The 1/2 pair
            // symmetry belongs only to the identical A+A encounter.
            double unit = w.factor / s.dt;
            double prob = s.rates.P_dim_raw(s.m, er, unit * bath(b), w.formation);
            kf = s.rates.rate11(s.m, 4 * er / m.m1) * prob * m.kappa(b + 1) *
                 (b == 1 ? 1. : .5) * s.a.cwfac[j] / m.weight(bin(b + 1));
        }
        if (a == 1 && b > 1 && b <= m.three_body_max_size && m.dimer_dissoc) {
            double eff = si == m.condensable_species ? 1. : m.carrier_efficiency;
            if (eff > 0)
                kd = eff * reverse_rate(m, b, fmax(w.temp, 0x1p-12), er, s.a.ceint[j],
                                        w.formation, r, split);
        }
        // Superpose independent reactive and scattering cross sections.
        // Even a singular TCE rate is tested against an enlarged NTC
        // envelope instead of clipping a probability at one.
        const double rate = binary_rate + kf + kd;
        major = fmax(major, rate);
        const double test = r.uniformOpen() * major;
        if (kf > 0) s.stats[c].peak = fmax(s.stats[c].peak, kf / major);
        if (test >= rate) return;
        ++s.stats[c].collisions;
        s.samples[c].collisions += rings ? s.a.cwfac[j] : 1.;
        const Velocity cm = centerOfMass(s.a.v[i], ma, s.a.v[j], mb);
        if (test < kf)
            form(i, j, b, er, cm);
        else if (test < kf + kd)
            dissociate(i, j, b, cm, split);
        else
            binary(i, j, a, b, ma, mb, er, cm);
    }
};

// Commit the longest conflict-free prefix of a warp of NTC proposals.
// Retry the first conflicting pair, so a particle selected twice is not
// biased out of the distribution. Third-body access is exclusive.
template<NucleationKernel kernel, bool extended = false>
__global__ void dense_monomers(const ClusterStepParameters s, SimulationParticle* p, const MixtureReactionChemistry* chem) {
    __shared__ int owner[512];
    // One warp per CTA. No other slice touches the ownership table.
    int job = blockIdx.x, l = lane();
    const int normal = extended ? 0 : s.ctrl->dense;
    for (; job < normal + s.ctrl->slices; job += gridDim.x) {
        int c = job < normal ? s.dense[job] : s.capacity_cells + job - normal;
        ClusterCellBinState& w = s.cells[c];
        int n = w.count[0], draws = w.draws;
        if (!draws) continue;
        math::Pcg32Generator r{}; r.seed(s.seed, int(unsigned(s.stream(c)) * warp + l), 16ULL * (s.step) + (c < s.nc ? 2 : 10));
        int coll = 0, clips = 0;
        double major = w.major[0], peak = 0;
        int x = 0, y = 0;
        bool retry = false;
        for (int base = 0; base < draws;) {
            if (l || !retry) {
                x = r.uniformIndex(n);
                y = r.uniformIndex(n - 1);
                y += y >= x;
            }
            int i = s.index(w, 0, x), j = s.index(w, 0, y);
            atomicExch(owner + x % 512, 32);
            atomicExch(owner + y % 512, 32);
            __syncwarp();
            atomicMin(owner + x % 512, l);
            atomicMin(owner + y % 512, l);
            __syncwarp();
            bool conflict = owner[x % 512] < l || owner[y % 512] < l;
            unsigned conflicts = __ballot_sync(mask, conflict);
            int width = min(draws - base, conflicts ? __ffs(conflicts) - 1 : 32);
            double next = major;
            CollisionTrial t{};
            if (l < width) {
                if constexpr (extended) {
                    if (s.a.csize[i] && s.a.csize[j]) {
                        CellReactionState cell{s, p, *chem, c, w, r};
                        int si = p[i].species, sj = p[j].species;
                        const double ma = chem->sp[si].mass, mb = chem->sp[sj].mass;
                        double cr2 = (s.a.v[i] - s.a.v[j]).normSquared();
                        t.er = .5 * (ma * mb / (ma + mb)) * cr2;
                        double kf = 0;
                        if (si == chem->m.condensable_species && sj == si && cell.eligible(1) > 0)
                            kf = s.rates.rate11(s.m, 4 * t.er / s.m.m1) *
                                 s.rates.P_dim_raw(s.m, t.er, w.factor / s.dt * cell.bath(1),
                                                   w.formation) /
                                 s.m.weight(1);
                        double rate = chem->rate(si, sj, cr2) + kf;
                        next = fmax(next, rate);
                        double test = r.uniformOpen() * next;
                        t.raw = kf / next;
                        t.accepted = test < rate;
                        t.form = test < kf;
                    }
                } else
                    t = trial<kernel>(s, w, i, j, next, r);
            }
            unsigned stops = __ballot_sync(mask, t.form || next > major);
            int take = stops ? __ffs(stops) : width;
            major = __shfl_sync(mask, next, take - 1);
            retry = !stops && take < 32;
            int ax = __shfl_sync(mask, x, take % 32), ay = __shfl_sync(mask, y, take % 32);
            if (!l) {
                x = ax;
                y = ay;
            }
            if constexpr (extended)
                if (l < take) peak = fmax(peak, t.raw);
            if (l < take && t.accepted) {
                ++coll;
                clips += t.raw > 1;
                peak = fmax(peak, t.raw);
                if (!t.form) {
                    if constexpr (extended) {
                        CellReactionState cell{s, p, *chem, c, w, r};
                        double ma = chem->sp[p[i].species].mass, mb = chem->sp[p[j].species].mass;
                        cell.binary(i, j, 1, 1, ma, mb, t.er,
                                    centerOfMass(s.a.v[i], ma, s.a.v[j], mb));
                    } else
                        elastic11(s.a, i, j, r);
                }
            }
            __syncwarp();
            if (l == take - 1 && t.form) {
                if constexpr (extended) {
                    CellReactionState cell{s, p, *chem, c, w, r};
                    cell.form(i, j, 1, t.er, (s.a.v[i] + s.a.v[j]) * .5);
                } else
                    nucleate<kernel>(s, c, i, j, t.er, r);
            }
            __syncwarp();
            base += take;
        }
        coll = int(sum(coll));
        clips = int(sum(clips));
        for (int i = 16; i; i >>= 1) peak = fmax(peak, __shfl_xor_sync(mask, peak, i));
        if (!l) {
            w.major[0] = major;
            tally(s.stats[c], draws, coll, clips, peak);
            s.samples[c].collisions += coll;
        }
        __syncwarp();
    }
}

template<bool partial>
__global__ void extended_collisions(const ClusterStepParameters s, SimulationParticle* p, const MixtureReactionChemistry* chem, bool rings) {
    for (int job = tid(); job < (partial ? s.ctrl->slices : s.ctrl->active);
         job += blockDim.x * gridDim.x) {
        int c = partial ? s.capacity_cells + job : s.active[job];
        ClusterCellBinState& w = s.cells[c];
        math::Pcg32Generator r{}; r.seed(s.seed, s.stream(c), 16ULL * (s.step) + (partial ? 13 : 7));
        CellReactionState cell{s, p, *chem, c, w, r};
        const ClusterPhysicsModel& m = chem->m;
#pragma unroll 1
        for (int x = 0; x < bins; ++x) {
            int nx = w.count[x];
            if (!nx) continue;
#pragma unroll 1
            for (int y = x; y < bins; ++y) {
                int ny = w.count[y];
                if (ny <= (x == y)) continue;
                int key = pair(x, y);
                if constexpr (partial) {
                    if (!key || (!x && s.cells[s.plans[w.plan].cell].count[y] < w.pitch)) continue;
                }
                CellReactionProposals trials;
                if (!trials.begin<partial>(s, c, key)) continue;
                if constexpr (!partial) {
                    trials.major = initial_extended(s, w, m, x, y);
                    trials.total = budget(s, w, x, y, trials.major, r);
                }
                const int local = trials.count();
                double major = trials.major;
                s.stats[c].attempts += local;
                for (int k = 0; k < local; ++k) {
                    int u = r.uniformIndex(nx), v = r.uniformIndex(ny - (x == y));
                    int i = s.index(w, x, u), j = s.index(w, y, v + (x == y && v >= u));
                    cell.encounter(i, j, trials.time(s.dt, k), major, rings);
                }
                w.major[key] = major;
            }
        }
    }
}

// A few dimers can dominate a reservoir cell even when they cannot
// fill all its slices. Redistribute *all* monomers over the smaller
// partner population. Only this warp touches the cell in this pass.
__global__ void sparse_bath(const ClusterStepParameters s, SimulationParticle* p, const MixtureReactionChemistry* chem, bool rings) {
    for (int job = blockIdx.x; job < s.ctrl->hot; job += gridDim.x) {
        const auto& plan = s.plans[job];
        ClusterCellBinState& parent = s.cells[plan.cell];
        int n = parent.count[0], rank = lane();
        for (int y = 1; y < bins; ++y) {
            int ny = parent.count[y], total = plan.draws[y];
            if (ny >= plan.parts || total <= 0) continue;
            int width = min(warp, ny);
            if (rank < width) {
                int c = plan.begin + rank;
                ClusterCellBinState& w = s.cells[c];
                int nx = portion(n, rank, width), nc = portion(ny, rank, width);
                w.pitch = width;
                w.count[0] = nx;
                int live = 0, carriers = 0;
                for (int k = 0; k < nx; ++k) {
                    int i = s.index(w, 0, k);
                    live += s.a.csize[i] != 0;
                    if (parent.carriers) carriers += p[i].species != chem->m.condensable_species;
                }
                w.available = live;
                w.carriers = carriers;
                math::Pcg32Generator r{}; r.seed(s.seed ^ 0xB8475196AD3EC579ULL, w.sequence * bins + y, 16ULL * (s.step) + (1));
                CellReactionState cell{s, p, *chem, c, w, r};
                double major = parent.major[y];
                // With only one or two partners per lane, equal trial counts
                // systematically shorten survival. Keep the full-cell draws
                // with replacement. Each lane skips to its own next index
                // in the same deterministic stream, then reacts in parallel.
                math::Pcg32Generator owners{}; owners.seed(s.seed ^ 0x53AB8949E4610D75ULL, plan.cell * bins + y, 16ULL * (s.step) + (2));
                if (!rank) s.stats[c].attempts += total; // includes tombstones
                for (int k = 0; k < total;) {
                    int dest;
                    do {
                        dest = owners.uniformIndex(ny);
                        ++k;
                    } while (k < total && (dest & (warp - 1)) != rank);
                    if ((dest & (warp - 1)) != rank) break;
                    int j = s.index(w, y, dest / warp);
                    if (nc == 1 && !s.a.csize[j]) break;
                    int i = s.index(w, 0, r.uniformIndex(nx));
                    cell.encounter(i, j, s.dt * (k - .5) / total, major, rings);
                }
                w.major[y] = major;
                w.pitch = plan.parts;
                w.count[0] = portion(n, rank, plan.parts);
            }
            __syncwarp();
        }
    }
}

template<bool extended> __global__ void evaporate(const ClusterStepParameters s, const MixtureReactionChemistry* chem) {
    for (int job = tid(); job < s.ctrl->mixed + s.ctrl->slices; job += blockDim.x * gridDim.x) {
        int c = job < s.ctrl->mixed ? s.mixed[job] : s.capacity_cells + job - s.ctrl->mixed;
        ClusterCellBinState& w = s.cells[c];
        if (c < s.nc && w.plan >= 0) continue;
        math::Pcg32Generator r{}; r.seed(s.seed, s.stream(c), 16ULL * (s.step) + (c < s.nc ? 5 : 14));
#pragma unroll 1
        for (int b = 1; b < bins; ++b)
            for (int k = 0; k < w.count[b]; ++k) {
                int i = s.index(w, b, k);
                if constexpr (extended)
                    advance(s, c, i, s.dt, r, chem->m);
                else
                    advance(s, c, i, s.dt, r, s.m);
            }
    }
}

__global__ void tiers(const ClusterStepParameters s) {
    for (int job = tid(); job < s.ctrl->mixed + s.ctrl->slices; job += blockDim.x * gridDim.x) {
        int c = job < s.ctrl->mixed ? s.mixed[job] : s.capacity_cells + job - s.ctrl->mixed;
        ClusterCellBinState& w = s.cells[c];
        if (c < s.nc && w.plan >= 0) continue;
        math::Pcg32Generator r{}; r.seed(s.seed, s.stream(c), 16ULL * (s.step) + (c < s.nc ? 6 : 15));
        for (int b = 1; b < bins; ++b) {
            for (int k = 0; k < w.count[b]; ++k) {
                int i = s.index(w, b, k), n = s.a.csize[i];
                if (!n) continue;
                int tier = s.m.target(n, b);
                double weight = s.m.weight(tier);
                double ratio = s.a.cwfac[i] / weight;
                if (ratio > s.cap) {
                    atomicExch(&s.ctrl->error, 1);
                    return;
                }
                int copies = int(ratio) + r.bernoulli(ratio - floor(ratio));
                if (ratio < 1) {
                    if (copies)
                        ++s.stats[c].kept;
                    else
                        ++s.stats[c].killed;
                }
                if (!copies) {
                    s.kill(w, i);
                    continue;
                }
                s.a.ctier[i] = tier;
                s.a.cwfac[i] = weight;
                s.copies[i] = copies;
                w.delta += copies - 1;
                if (w.delta > s.cap) {
                    atomicExch(&s.ctrl->error, 1);
                    return;
                }
                s.stats[c].clones += copies - 1;
            }
        }
    }
}
// One warp owns the physical cell. No global atomics on majorants,
// statistics or product tails. Product chains stay independent: a scan
// gives each chain a deterministic range after the parent products.
__global__ void merge_hot(const ClusterStepParameters s) {
    for (int job = tid() / warp; job < s.ctrl->hot; job += gridDim.x * (block / warp)) {
        const auto& plan = s.plans[job];
        int c = plan.cell, l = lane(), offset = 0;
        ClusterCellBinState& w = s.cells[c];
        Count delta = 0;
        ClusterReactionCounters a{};
        double nuc = 0, stick = 0, coal = 0, evap = 0, coll = 0;
        for (int i = 0; i < plan.parts; i += warp) {
            int u = plan.begin + i + l;
            bool valid = i + l < plan.parts;
            int end = prefix(valid ? s.cells[u].born : 0);
            if (valid) {
                ClusterCellBinState& slice = s.cells[u];
                slice.draws = offset + end - slice.born;
                delta += slice.delta;
                auto& z = s.samples[u];
                nuc += z.nuc;
                stick += z.stick;
                coal += z.coal;
                evap += z.evap;
                coll += z.collisions;
                auto& b = s.stats[u];
                a.attempts += b.attempts;
                a.collisions += b.collisions;
                a.nuc += b.nuc;
                a.stick += b.stick;
                a.coal += b.coal;
                a.evap += b.evap;
                a.heat += b.heat;
                a.diss += b.diss;
                a.kept += b.kept;
                a.killed += b.killed;
                a.clones += b.clones;
                a.clips += b.clips;
                a.peak = fmax(a.peak, b.peak);
            }
            offset += __shfl_sync(mask, end, 31);
        }
        for (int key = l; key < pairs; key += warp) {
            if (plan.draws[key] < 0) continue;
            double major = w.major[key];
            for (int i = 0; i < plan.parts; ++i)
                major = fmax(major, s.cells[plan.begin + i].major[key]);
            w.major[key] = major;
        }
        auto add = [l](auto& dst, auto value) {
            for (int i = 16; i; i >>= 1) value += __shfl_down_sync(mask, value, i);
            if (!l) dst += value;
        };
        auto& b = s.stats[c];
        add(b.attempts, a.attempts);
        add(b.collisions, a.collisions);
        add(b.nuc, a.nuc);
        add(b.stick, a.stick);
        add(b.coal, a.coal);
        add(b.evap, a.evap);
        add(b.heat, a.heat);
        add(b.diss, a.diss);
        add(b.kept, a.kept);
        add(b.killed, a.killed);
        add(b.clones, a.clones);
        add(b.clips, a.clips);
        auto& z = s.samples[c];
        add(z.nuc, nuc);
        add(z.stick, stick);
        add(z.coal, coal);
        add(z.evap, evap);
        add(z.collisions, coll);
        for (int i = 16; i; i >>= 1) {
            delta += __shfl_down_sync(mask, delta, i);
            a.peak = fmax(a.peak, __shfl_down_sync(mask, a.peak, i));
        }
        if (!l) {
            b.peak = fmax(b.peak, a.peak);
            delta += w.delta;
            if (delta > s.cap - w.stride)
                atomicExch(&s.ctrl->error, 1);
            else
                w.delta = int(delta);
        }
    }
}

__global__ void lengths(const ClusterStepParameters s, int* count) {
    int c = tid();
    if (c >= s.nc) return;
    int n = s.off[c + 1] - s.off[c];
    count[c] = n ? n + s.cells[c].delta : 0;
}
template<bool tiered>
__global__ void scatter(const ClusterStepParameters s, ClusterParticleFields alt, const SimulationParticle* __restrict__ p,
                        SimulationParticle* __restrict__ out, const int* __restrict__ off) {
    int l = lane();
    for (int job = tid() / warp; job < s.ctrl->active; job += gridDim.x * (block / warp)) {
        int c = s.active[job];
        const ClusterCellBinState& w = s.cells[c];
        int dst = off[c];
        const int last = s.off[c + 1];
        for (int base = s.off[c]; base < last; base += warp) {
            int i = base + l;
            int size = i < last ? s.a.csize[i] : 0;
            int n = size ? 1 : 0;
            int end;
            if constexpr (tiered) {
                if (size && s.a.ctier[i]) n = s.copies[i];
                end = prefix(n);
            } else {
                end = __popc(__ballot_sync(mask, n) & (mask >> (31 - l)));
            }
            if (n) {
                ClusterParticleState q = s.a.get(i);
                auto particle = p[i];
                mirror(particle, q.v);
                if constexpr (!tiered) {
                    q.ctier = bin(size);
                    alt.put(dst + end - 1, q);
                    out[dst + end - 1] = particle;
                } else {
                    for (int k = dst + end - n; k < dst + end; ++k) {
                        alt.put(k, q);
                        out[k] = particle;
                    }
                }
            }
            dst += __shfl_sync(mask, end, 31);
        }
        auto emit = [&](const ClusterCellBinState& src, int dest, int lane, int width) {
            int tail = src.tail;
            for (int j = src.born; j > 0;) {
                int size = (j - 1) % chunk + 1;
                j -= size;
                for (int h = lane; h < size; h += width) {
                    auto q = s.products[tail + h];
                    int k = dest + j + h, b = bin(q.size);
                    auto particle = p[q.source];
                    mirror(particle, q.v);
                    alt.put(k, {q.v, q.eint, s.m.weight(b), q.size, b});
                    out[k] = particle;
                }
                tail = s.products[tail].prev;
            }
        };
        emit(w, dst, l, warp);
        if (w.plan >= 0) {
            const auto& plan = s.plans[w.plan];
            for (int i = l; i < plan.parts; i += warp) {
                const ClusterCellBinState& slice = s.cells[plan.begin + i];
                emit(slice, dst + w.born + slice.draws, 0, 1);
            }
        }
    }
}
// Saturation makes the scan safe even for pathological clone ratios.
// A failed step cannot scatter or expose out-of-range CSR offsets to an
// already queued successor. size() reports the sticky error to the caller.
struct CappedAdd {
    int cap;
    DSMC_HD int operator()(int a, int b) const { return a > cap - b ? cap + 1 : a + b; }
};
__global__ void finish(const int* count, int* off, int n, KernelControlParameters* ctrl, int cap) {
    off[n] = CappedAdd{cap}(off[n - 1], count[n - 1]);
    if (off[n] > cap) ctrl->error = 1;
    if (ctrl->error) {
        ctrl->active = 0;
        for (int i = 0; i <= n; ++i) off[i] = 0;
    }
}
std::size_t scan_bytes(int cap, int nc) {
    std::size_t compact = 0, offsets = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, compact, (int*)nullptr, (int*)nullptr, cap);
    cub::DeviceScan::ExclusiveScan(nullptr, offsets, (int*)nullptr, (int*)nullptr, CappedAdd{cap},
                                   0, nc);
    return std::max(compact, offsets);
}

// Monomer peculiar energy and cluster internal temperature need separate
// denominators. Accumulate extensive moments before taking time averages.
template<bool count_dimers, class Material>
__global__ void measure_cells(ClusterParticleFields a, const int* off, int nc, Material m, ClusterCellMoments* dst,
                              ClusterDiagnosticSample* sample, double* dimers, const SimulationParticle* p,
                              const MixtureReactionChemistry* chem, CarrierGasMoments* gas) {
    int c = tid() / warp, l = lane();
    if (c >= nc) return;
    ClusterCellMoments z{};
    CarrierGasMoments bath{};
    double hist = 0, clu_m2 = 0;
    for (int j = off[c]; j < off[c + 1]; j += warp) {
        int i = j + l, b = 0;
        double weight = 0, dimer = 0;
        if (i < off[c + 1]) {
            ClusterParticleState q = a.get(i);
            double mass = q.csize * q.cwfac, v2 = q.v.normSquared();
            bool carrier = false;
            if constexpr (std::is_same_v<Material, ClusterPhysicsModel>) {
                if (gas && p[i].species != chem->m.condensable_species) {
                    carrier = true;
                    const auto& sp = chem->sp[p[i].species];
                    mass *= sp.mass / m.m1;
                    bath.count += q.cwfac;
                    bath.mass += mass;
                    if (sample) {
                        InternalEnergyModes modes(sp, p[i], q.ceint);
                        bath.rot += modes.rot;
                        bath.vib += modes.vib;
                        bath.zr += sp.zeta_rot;
                        bath.zv += sp.zeta_vib;
                    }
                }
            }
            if (!carrier) z.atoms += mass;
            z.momentum += q.v * mass;
            z.all_v2 += mass * v2;
            if (carrier) z.energy += .5 * m.m1 * mass * v2 + q.cwfac * q.ceint;
            else z.energy += q.cwfac * (.5 * m.m1 * q.csize * v2 + q.ceint - m.bind(q.csize));
            b = bin(q.csize);
            weight = q.cwfac;
            if constexpr (count_dimers) dimer = q.csize == 2 ? weight : 0.;
            if (b) {
                z.clusters += weight;
                if (sample) clu_m2 += mass * q.csize;
                z.internal += weight * q.ceint;
                z.dof += weight * zeta(q.csize);
            } else {
                if (!carrier) z.mon += weight;
                z.mono_v += q.v * mass;
                z.mono_v2 += mass * v2;
            }
        }
#pragma unroll
        for (int k = 1; k < bins; ++k) {
            double v = sum(b == k ? weight : 0.);
            if (l == k) hist += v;
        }
        // Bin 1 also includes trimers. Use one spare lane to accumulate
        // the exact dimer count, including its statistical tier weight.
        if constexpr (count_dimers) {
            double v = sum(dimer);
            if (l == bins) hist += v;
        }
    }
    if constexpr (count_dimers) {
        if (l == bins) dimers[c] += hist;
    }
    if (sample) {
        const double m2 = sum(clu_m2);
        if (!l) sample[c].clu_m2 += m2;
    }
    auto add = [&](double v, double& field, double* agg) {
        double x = sum(v);
        if (!l) {
            field = x;
            if (agg) *agg += x;
        }
    };
    if constexpr (std::is_same_v<Material, ClusterPhysicsModel>) {
        if (gas) {
            auto& a = gas[c];
            add(bath.count, a.count, sample ? &a.count_sum : nullptr);
            add(bath.mass, a.mass, sample ? &a.mass_sum : nullptr);
            if (sample) {
                double rot = sum(bath.rot), vib = sum(bath.vib);
                double zr = sum(bath.zr), zv = sum(bath.zv);
                if (!l) {
                    a.rot += rot;
                    a.vib += vib;
                    a.zr += zr;
                    a.zv += zv;
                }
            }
        }
    }
    ClusterCellMoments& d = dst[c];
    ClusterCellMoments* h = sample ? &sample[c].sums : nullptr;
#define MOM(f) add(z.f, d.f, h ? &h->f : nullptr)
    MOM(mon);
    MOM(atoms);
    MOM(clusters);
    MOM(energy);
    MOM(internal);
    MOM(dof);
    MOM(mono_v2);
    MOM(all_v2);
    for (int j = 0; j < 3; ++j) {
        MOM(mono_v[j]);
        MOM(momentum[j]);
    }
#undef MOM
    if (l > 0 && l < bins) {
        d.hist[l - 1] = hist;
        if (h) h->hist[l - 1] += hist;
    }
}

// Stations use particle positions, independent of mesh cuts and compact
// CSR indices. Flush one sum per occupied block bin to global memory.
constexpr int tile_rows = 16;
template<bool mixture>
__global__ void station_histogram(ClusterParticleFields a, const SimulationParticle* p, int n, CartesianBlock g, bool axial,
                                  bool weighted, double left, double right, double radius,
                                  int rows, double* out, int condensable) {
    extern __shared__ double hist[];
    for (int base = blockIdx.y * tile_rows; base < rows; base += gridDim.y * tile_rows) {
        const int count = min(tile_rows, rows - base) * csd_bins;
        for (int k = threadIdx.x; k < count; k += blockDim.x) hist[k] = 0;
        __syncthreads();
        for (int i = tid(); i < n; i += gridDim.x * blockDim.x) {
            if constexpr (mixture)
                if (p[i].species != condensable) continue;
            const auto x = p[i].x;
            if (x[0] < left || x[0] >= right) continue;
            const double y = x[1] - .5 * (g.glo[1] + g.ghi[1]);
            const double z = x[2] - .5 * (g.glo[2] + g.ghi[2]);
            const double r = axial ? x[1] : sqrt(y * y + z * z);
            if (r >= radius) continue;
            const int row = min(rows - 1, int(r * rows / radius)) - base;
            if (row < 0 || row >= tile_rows) continue;
            const double w = axial ? axis::weight(g, axis::ring(g, r), weighted) : 1.;
            atomicAdd(hist + row * csd_bins + csd_bin(a.csize[i]), w * a.cwfac[i]);
        }
        __syncthreads();
        for (int k = threadIdx.x; k < count; k += blockDim.x)
            if (hist[k]) atomicAdd(out + base * csd_bins + k, hist[k]);
        __syncthreads();
    }
}
} // namespace

std::size_t ClusterSimulationState::per_slot() {
    constexpr auto partial =
        sizeof(ClusterCellBinState) + sizeof(ClusterReactionCounters) + sizeof(ClusterDiagnosticSample) + chunk * sizeof(EmittedProductRecord);
    return 2 * sizeof(ClusterParticleState) + (bins + 1) * sizeof(int) + sizeof(double) + sizeof(EmittedProductRecord) +
           (partial + grain - 1) / grain + (sizeof(HotCellPartitionPlan) + hot_min - 1) / hot_min;
}
std::size_t ClusterSimulationState::per_cell(bool mixture) {
    return sizeof(ClusterCellBinState) + chunk * sizeof(EmittedProductRecord) + 4 * sizeof(int) + sizeof(ClusterReactionCounters) +
           sizeof(ClusterCellMoments) + sizeof(ClusterDiagnosticSample) + (mixture ? sizeof(CarrierGasMoments) : 0);
}
std::size_t ClusterSimulationState::fixed(int cap, int nc, const ClusterPhysicsModel& m, bool mixture) {
    const auto reg_bytes =
        m.nucleation_kernel == NucleationKernel::Regularized ? sizeof(RegularizedNucleationTable) : 0;
    return (mixture || m.extended() ? sizeof(MixtureReactionChemistry) : 0) + reg_bytes + scan_bytes(cap, nc) +
           sizeof(KernelRateTable) * nt + sizeof(KernelControlParameters) + chunk * sizeof(EmittedProductRecord) + sizeof(int) + 8192;
}
// Axisymmetric standard gas uses the same FP64 transport, sort and wire
// records, without allocating the chemistry tables or reaction scratch.
void ClusterSimulationState::allocate_transport(DeviceMemoryPool& arena, int n) {
    cap = n;
    for (ClusterParticleFields* a : {&cur, &alt}) {
        *a = {arena.allocate<Velocity>(n), arena.allocate<double>(n), arena.allocate<double>(n),
              arena.allocate<int>(n), arena.allocate<int>(n)};
    }
    bytes = scan_bytes(cap, cells);
    temp = arena.allocateBytes(bytes);
}
void ClusterSimulationState::allocate(DeviceMemoryPool& arena, const ClusterPhysicsModel& m, int n, int nc, cudaStream_t stream,
                         int csd_values, const GasMixture& gas) {
    model = m;
    if (gas.n > maxSpeciesCount || m.condensable_species < 0 || m.condensable_species >= gas.n)
        throw std::runtime_error("cluster: invalid condensable species");
    if (m.tabulated()) model.D2_K = m.D2() / kBoltzmann;
    if (gas.n > 1 || model.extended()) {
        chemistry = arena.allocate<MixtureReactionChemistry>(1);
        const MixtureReactionChemistry h(model, gas);
        check(cudaMemcpy(chemistry, &h, sizeof(h), cudaMemcpyHostToDevice));
    }
    if (gas.n > 1) carriers = arena.allocate<CarrierGasMoments>(nc);
    rates = ClusterReactionRates(m);
    cells = nc;
    allocate_transport(arena, n);
    list = arena.allocate<int>(size_t(n) * bins);
    copies = arena.allocate<int>(n);
    time = arena.allocate<double>(n);
    next_off = arena.allocate<int>(nc + 1);
    active = arena.allocate<int>(nc);
    dense = arena.allocate<int>(nc);
    mixed = arena.allocate<int>(nc);
    const int slots = nc + n / grain;
    plans = arena.allocate<HotCellPartitionPlan>(n / hot_min);
    work = arena.allocate<ClusterCellBinState>(slots);
    stats = arena.allocate<ClusterReactionCounters>(slots);
    samples = arena.allocate<ClusterDiagnosticSample>(slots);
    if (csd_values) {
        csd = arena.allocate<double>(csd_values);
        check(cudaMemsetAsync(csd, 0, sizeof(double) * csd_values, stream));
    }
    moments = arena.allocate<ClusterCellMoments>(nc);
    product = arena.allocate<EmittedProductRecord>(n + chunk * (slots + 1));
    control = arena.allocate<KernelControlParameters>(1);
    table = arena.allocate<KernelRateTable>(nt);
    if (m.nucleation_kernel == NucleationKernel::Regularized) {
        reg = arena.allocate<RegularizedNucleationTable>(1);
        const RegularizedNucleationTable normalization(model);
        check(cudaMemcpy(reg, &normalization, sizeof(normalization), cudaMemcpyHostToDevice));
    }
    const bool legacy_cut = m.nucleation_kernel == NucleationKernel::Tce && m.kr_b <= -1.5;
    std::vector<KernelRateTable> lut(nt);
    for (int k = 0; k < nt; ++k) {
        double t = exp2(k / 64. - 12);
        lut[k] = {!chemistry && m.dimer_dissoc ? diss_scale(m, t) : 0.,
                  legacy_cut ? cutoff_rate(model, t) : 0.};
    }
    check(cudaMemcpyAsync(table, lut.data(), nt * sizeof(KernelRateTable), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(control, 0, sizeof(KernelControlParameters), stream));
    check(cudaMemsetAsync(stats, 0, nc * sizeof(ClusterReactionCounters), stream));
    reset(nc, stream);
    check(cudaStreamSynchronize(stream));
}
void ClusterSimulationState::reset(int nc, cudaStream_t stream) {
    if (carriers) check(cudaMemsetAsync(carriers, 0, nc * sizeof(CarrierGasMoments), stream));
    check(cudaMemsetAsync(work, 0, nc * sizeof(ClusterCellBinState), stream));
    check(cudaMemsetAsync(samples, 0, nc * sizeof(ClusterDiagnosticSample), stream));
}
void ClusterSimulationState::init(const SimulationParticle* p, int start, int n, cudaStream_t stream) {
    if (!n) return;
    if (carriers) initialize<true><<<blocks(n), block, 0, stream>>>(cur, p, start, n);
    else initialize<false><<<blocks(n), block, 0, stream>>>(cur, p, start, n);
}
void ClusterSimulationState::move_box(SimulationParticle* p, int n, const CartesianBlock& g, const BoundaryParameters& bc,
                         const std::array<BoundaryKind, 6>& kinds, double dt, std::uint64_t seed,
                         int step, cudaStream_t stream) const {
    if (!n) return;
    if (carriers)
        flight<true><<<blocks(n), block, 0, stream>>>(cur, p, n, g, bc, kinds, dt, model.m1,
                                                     model.alpha_int, seed, step, chemistry);
    else
        flight<false><<<blocks(n), block, 0, stream>>>(cur, p, n, g, bc, kinds, dt, model.m1,
                                                      model.alpha_int, seed, step, nullptr);
}
void ClusterSimulationState::gather(const int* perm, int n, cudaStream_t stream) {
    if (n) gather_state<<<blocks(n), block, 0, stream>>>(cur, alt, perm, n);
    std::swap(cur, alt);
}
int ClusterSimulationState::compact(const SimulationParticle* p, SimulationParticle* out, int n, int* marks, int* pos,
                       cudaStream_t stream) {
    if (!n) return 0;
    mark<<<blocks(n), block, 0, stream>>>(p, marks, n);
    check(cub::DeviceScan::ExclusiveSum(temp, bytes, marks, pos, n, stream));
    compact_state<<<blocks(n), block, 0, stream>>>(cur, alt, p, out, marks, pos, n);
    int last, keep;
    check(cudaMemcpyAsync(&last, pos + n - 1, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&keep, marks + n - 1, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    std::swap(cur, alt);
    return last + keep;
}
void ClusterSimulationState::pack(const SimulationParticle* p, const int* idx, SimulationParticle* dest, int n, const CartesianBlock& g,
                     int axis, int side, cudaStream_t stream) {
    if (n)
        pack_state<<<blocks(n), block, 0, stream>>>(cur, p, idx, reinterpret_cast<ClusterParticlePacket*>(dest), n,
                                                    g, axis, side);
}
void ClusterSimulationState::append(SimulationParticle* p, int tail, const SimulationParticle* src, int n, cudaStream_t stream) {
    if (n)
        unpack<<<blocks(n), block, 0, stream>>>(cur, p, tail, reinterpret_cast<const ClusterParticlePacket*>(src),
                                                n);
}
void ClusterSimulationState::step(SimulationParticle*& p, SimulationParticle*& out, int*& off, int* count, int nc,
                     const float* fraction, double density, double dt, std::uint64_t seed, int it,
                     cudaStream_t stream, const double* cell_density) {
    if (!nc) return;
    ClusterStepParameters s{cur,     off,   {fraction}, work,    control,
           product, list,  copies,     active,  dense,
           mixed,   time,  stats,      samples, table,
           model,   rates, density,    dt,      seed,
           it,      nc,    cells,      cap,     split_hot ? plans : nullptr};
    // Error is sticky across asynchronous steps.
    check(cudaMemsetAsync(control, 0, offsetof(KernelControlParameters, error), stream));
    // Only prepare and the CSR lengths and offsets require the entire grid.
    // Grid-stride consumers read device queue lengths. The caps bound
    // empty blocks even on vacuum-filled domains, without a D2H fence.
    int teams = blocks(nc * warp);
    const bool split = split_hot && cap >= (chemistry ? hot_min : legacy_min);
    int hot = std::min(512, blocks(std::min(nc, cap / hot_min) * warp));
    int batches = std::min(2048, cap / grain);
    int work_blocks = std::min(512, blocks(nc + (split ? cap / grain : 0)));
    int split_blocks = std::min(2048, std::max(1, (cap / grain + warp - 1) / warp));
    int active_blocks = std::min(8192, teams);
    int cell_blocks = std::min(512, blocks(nc));
    auto collide = [&]<bool rings>() {
        if constexpr (rings) s.cell_density = cell_density;
        // Dispatch once per step. No kernel selection or normalization
        // work in the default TCE pair loop.
        auto form = [&]<NucleationKernel kernel>() {
            if (chemistry) {
                prepare<rings, kernel, true><<<teams, block, 0, stream>>>(s, reg, chemistry, p);
                if (split) {
                    partition<true><<<hot, block, 0, stream>>>(s, chemistry, p);
                    dense_monomers<NucleationKernel::Tce, true>
                        <<<batches, warp, 0, stream>>>(s, p, chemistry);
                    extended_collisions<true>
                        <<<split_blocks, warp, 0, stream>>>(s, p, chemistry, rings);
                    sparse_bath<<<std::min(2048, hot * 4), warp, 0, stream>>>(s, p, chemistry,
                                                                              rings);
                }
                return;
            }
            prepare<rings, kernel><<<teams, block, 0, stream>>>(s, reg, nullptr, nullptr);
            if (split) partition<false><<<hot, block, 0, stream>>>(s, nullptr, nullptr);
            monomers<kernel><<<cell_blocks, block, 0, stream>>>(s);
            dense_monomers<kernel>
                <<<std::max(batches, active_blocks), warp, 0, stream>>>(s, nullptr, nullptr);
        };
        using K = NucleationKernel;
        switch (model.nucleation_kernel) {
        case K::Regularized: form.template operator()<K::Regularized>(); break;
        case K::Cutoff: form.template operator()<K::Cutoff>(); break;
        default: form.template operator()<K::Tce>(); break;
        }
        if (chemistry) {
            extended_collisions<false><<<cell_blocks, block, 0, stream>>>(s, p, chemistry, rings);
            return;
        }
        if (split) collisions<rings, true><<<split_blocks, warp, 0, stream>>>(s);
        collisions<rings, false><<<cell_blocks, block, 0, stream>>>(s);
    };
    if (cell_density)
        collide.operator()<true>();
    else
        collide.operator()<false>();
    if (model.evaporation) {
        if (chemistry)
            evaporate<true><<<work_blocks, block, 0, stream>>>(s, chemistry);
        else
            evaporate<false><<<work_blocks, block, 0, stream>>>(s, nullptr);
    }
    if (model.tiered) tiers<<<work_blocks, block, 0, stream>>>(s);
    if (split) merge_hot<<<hot, block, 0, stream>>>(s);
    lengths<<<blocks(nc), block, 0, stream>>>(s, count);
    check(cub::DeviceScan::ExclusiveScan(temp, bytes, count, next_off, CappedAdd{cap}, 0, nc,
                                         stream));
    finish<<<1, 1, 0, stream>>>(count, next_off, nc, control, cap);
    if (model.tiered)
        scatter<true><<<active_blocks, block, 0, stream>>>(s, alt, p, out, next_off);
    else
        scatter<false><<<active_blocks, block, 0, stream>>>(s, alt, p, out, next_off);
    check(cudaGetLastError());
    std::swap(cur, alt);
    std::swap(p, out);
    std::swap(off, next_off);
}
int ClusterSimulationState::size(const int* off, int nc, cudaStream_t stream, int* slices) const {
    int n;
    KernelControlParameters result;
    check(cudaMemcpyAsync(&n, off + nc, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&result, control, sizeof(result), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (slices) *slices = result.slices;
    if (result.error == 2) throw std::runtime_error("cluster NTC budget overflow: decrease dt");
    if (result.error || n > cap)
        throw std::runtime_error("cluster capacity exceeded: increase max_particles");
    return n;
}
void ClusterSimulationState::measure(const int* off, int nc, bool sample, cudaStream_t stream, double* dimers,
                        const SimulationParticle* p) {
    if (!nc) return;
    if (carriers && !p) throw std::runtime_error("cluster mixture requires particle species");
    auto launch = [&]<class Material>(Material m) {
        if (sample && dimers)
            measure_cells<true><<<blocks(nc * warp), block, 0, stream>>>(
                cur, off, nc, m, moments, samples, dimers, p, chemistry, carriers);
        else
            measure_cells<false><<<blocks(nc * warp), block, 0, stream>>>(
                cur, off, nc, m, moments, sample ? samples : nullptr, nullptr, p, chemistry, carriers);
    };
    if (chemistry) launch(model);
    else launch(model.base());
}
void ClusterSimulationState::sample_csd(const std::vector<SizeDistributionStation>& stations, const SimulationParticle* p, int n,
                           const CartesianBlock& g, bool axial, bool weighted, cudaStream_t stream) const {
    if (!n) return;
    double* dest = csd;
    for (const auto& st : stations) {
        const double left = st.x - .5 * st.dx, right = st.x + .5 * st.dx;
        if (left < g.hi[0] && right > g.lo[0]) {
            const int tiles = (st.r_bins + tile_rows - 1) / tile_rows;
            dim3 grid(std::min(512, blocks(n)), std::min(65535, tiles));
            const auto bytes = std::min(st.r_bins, tile_rows) * csd_bins * sizeof(double);
            if (carriers)
                station_histogram<true><<<grid, block, bytes, stream>>>(
                    cur, p, n, g, axial, weighted, left, right, st.r_max, st.r_bins, dest,
                    model.condensable_species);
            else
                station_histogram<false><<<grid, block, bytes, stream>>>(
                    cur, p, n, g, axial, weighted, left, right, st.r_max, st.r_bins, dest, 0);
            check(cudaGetLastError());
        }
        dest += st.r_bins * csd_bins;
    }
}
void ClusterSimulationState::bath_state(int n, double* acc, cudaStream_t stream, const SimulationParticle* p) const {
    if (carriers && !p) throw std::runtime_error("cluster mixture requires particle species");
    check(cudaMemsetAsync(acc, 0, (carriers ? 6 : 5) * sizeof(double), stream));
    if (!n) return;
    if (carriers) bath_sum<true><<<blocks(n), block, 0, stream>>>(cur, n, acc, p, chemistry);
    else bath_sum<false><<<blocks(n), block, 0, stream>>>(cur, n, acc, nullptr, nullptr);
}
void ClusterSimulationState::bath_scale(SimulationParticle* p, int n, Velocity u, double factor,
                           cudaStream_t stream) const {
    if (n) bath_apply<<<blocks(n), block, 0, stream>>>(cur, p, n, u, factor);
}
void ClusterSimulationState::accelerate(SimulationParticle* p, int n, Velocity dv, cudaStream_t stream) {
    if (n) kick<<<blocks(n), block, 0, stream>>>(cur, p, n, dv);
}
} // namespace dsmc::cluster
