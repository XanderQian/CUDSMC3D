#include "cluster/device.cuh"
#include "cluster/kinetics.cuh"
#include "cluster/regularization.hpp"
#include "axisymmetric/geometry.hpp"
#include <cub/cub.cuh>
#include <vector>
#include <stdexcept>

namespace dsmc::cluster {

constexpr int block = 128, warp = 32, chunk = 8;
constexpr unsigned mask = 0xffffffff;
constexpr int nt = 2049;
struct Table {
    double diss, cut;
};
struct Product {
    Velocity v;
    double eint;
    int source, size, prev;
};
struct Cell {
    double major[pairs], temp;
    int count[bins], start, stride, draws;
    int born, delta, tail, available;
    double third_body, factor;
    union {
        double diss;       // original dimer LUT
        double carriers;   // opt-in kinetics counts live spectators
    };
    double formation;
};
struct Control {
    int active, dense, mixed, extra;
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
__device__ void mirror(Particle& p, Velocity v) {
    for (int d = 0; d < 3; ++d) p.v[d] = float(v[d]);
}

template<bool mixture>
__global__ void initialize(Arrays a, const Particle* p, int start, int n) {
    int j = tid();
    if (j >= n) return;
    int i = start + j;
    auto v = p[i].v;
    double e = mixture ? double(p[i].e_rot) + p[i].e_vib : 0.;
    a.put(i, {{v[0], v[1], v[2]}, e, 1, 1, 0});
}
__global__ void gather_state(Arrays a, Arrays b, const int* perm, int n) {
    int i = tid();
    if (i < n) b.put(i, a.get(perm[i]));
}
__global__ void mark(const Particle* p, int* marks, int n) {
    int i = tid();
    if (i < n) marks[i] = !p[i].flag;
}
__global__ void compact_state(Arrays a, Arrays b, const Particle* p, Particle* out,
                              const int* marks, const int* pos, int n) {
    int i = tid();
    if (i >= n) return;
    if (marks[i]) {
        int j = pos[i];
        b.put(j, a.get(i));
        out[j] = p[i];
    }
}
__global__ void pack_state(Arrays a, const Particle* p, const int* idx, Wire* dest, int n, Grid g,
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
__global__ void unpack(Arrays a, Particle* p, int tail, const Wire* src, int n) {
    int i = tid();
    if (i >= n) return;
    p[tail + i] = src[i].p;
    a.put(tail + i, src[i].state);
}
// The thermal bath acts only on monomers, like SPARTA's cluster thermostat.
// Sum the first two monomer velocity moments, then use the same global
// factor on every rank. No changes to binding or internal reservoirs.
template<bool mixture>
__global__ void bath_sum(Arrays a, int n, double* acc, const Particle* p, const Chemistry* chem) {
    int i = tid();
    bool mon = i < n && a.csize[i] == 1;
    Velocity v = mon ? a.v[i] : Velocity{};
    double mass = 1.;
    if constexpr (mixture) {
        mass = mon ? chem->sp[p[i].species].mass / chem->m.m1 : 0.;
        double total = sum(mass);
        if (!lane() && total) atomicAdd(acc + 5, total);
    }
    double number = sum(mon), v2 = sum(mass * v.norm2());
    v *= mass;
    for (int d = 0; d < 3; ++d) v[d] = sum(v[d]);
    if (!lane() && number) {
        atomicAdd(acc, number);
        for (int d = 0; d < 3; ++d) atomicAdd(acc + d + 1, v[d]);
        atomicAdd(acc + 4, v2);
    }
}
__global__ void bath_apply(Arrays a, Particle* p, int n, Velocity u, double factor) {
    int i = tid();
    if (i >= n || a.csize[i] != 1) return;
    a.v[i] = u + (a.v[i] - u) * factor;
    mirror(p[i], a.v[i]);
}

__global__ void kick(Arrays a, Particle* p, int n, Velocity dv) {
    int i = tid();
    if (i >= n) return;
    a.v[i] += dv;
    mirror(p[i], a.v[i]);
}

// Plane-only domains need no quadrics, image tables or STL scratch.
// FP64 flight and exact periodic folding for undecomposed axes. At a
// rank boundary leave the coordinate outside for mark_axis / pack_state.
template<bool mixture>
__global__ void flight(Arrays a, Particle* p, int n, Grid g, BCParams bc,
                       const __grid_constant__ std::array<BCKind, 6> kinds, double dt, double m1,
                       double alpha, std::uint64_t seed, int step, const Chemistry* chem) {
    int i = tid();
    if (i >= n || p[i].flag) return;
    Velocity x{p[i].x[0], p[i].x[1], p[i].x[2]}, v = a.v[i];
    int size = a.csize[i];
    Pcg rng;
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
        BCKind kind = kinds[f];
        if (kind == BCKind::Inlet || kind == BCKind::Outlet) {
            p[i].flag = flag_dead();
            return;
        }
        if (!seeded && kind != BCKind::WallSpecular) {
            rng.seed(seed, i, 0xBEEF + std::uint64_t(step));
            seeded = true;
        }
        int axis = f / 2;
        if (kind == BCKind::WallDiffuse ||
            (kind == BCKind::WallMixed && rng.uniform() < bc.alpha[f])) {
            double mass = mixture ? chem->sp[p[i].species].mass : m1;
            const double scale = sqrt(2 * kBoltzmann * bc.T[f] / (size * mass));
            double u = (rng.next() + .5) * 0x1p-32;
            double vn = -face_side(f) * scale * sqrt(-log(u));
            double vt = scale * sqrt(-log((rng.next() + .5) * 0x1p-32)), sn, cs;
            sincospi((rng.next() + .5) * 0x1p-31, &sn, &cs);
#pragma unroll
            for (int d = 0; d < 3; ++d)
                v[d] = bc.vel[f][d] + (axis == d ? vn : axis == (d + 1) % 3 ? vt * sn : vt * cs);
            if (size > 1) a.ceint[i] = wall_internal(rng, size, a.ceint[i], bc.T[f], alpha);
            else if constexpr (mixture)
                a.ceint[i] = thermal_modes(p[i], chem->sp[p[i].species], rng, bc.T[f]);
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

struct Step {
    Arrays a;
    const int* off;
    union {
        const float* frac;
        const double* cell_density;
    };
    Cell* cells;
    Control* ctrl;
    Product* products;
    int *list, *copies, *active, *dense, *mixed;
    double* time;
    Counters* stats;
    Sample* samples;
    const Table* table;
    BaseModel m;
    Rates rates;
    double density, dt;
    std::uint64_t seed;
    int step, nc, cap;

    __device__ int index(const Cell& w, int b, int k) const {
        return list[w.start + size_t(b) * w.stride + k];
    }
    __device__ void kill(Cell& w, int i) const {
        a.csize[i] = 0;
        --w.delta;
    }
    // One writer per reacting cell. The first eight products have reserved
    // slots. Allocate overflow in chunks, never an atomic per particle.
    __device__ void add(Cell& w, int i, Velocity v, int size = 1, double e = 0) const {
        int j = w.born++;
        if (j % chunk == 0) {
            int prev = w.tail;
            w.tail = j ? nc * chunk + atomicAdd(&ctrl->extra, chunk) : int(&w - cells) * chunk;
            if (w.tail >= nc * chunk + cap) {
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

__device__ int budget(const Step& s, Cell& w, int a, int b, double major, Random& r) {
    double pairs = a == b ? .5 * w.count[a] * (w.count[a] - 1) : double(w.count[a]) * w.count[b];
    double x = pairs * s.m.weight(a) * w.factor * major;
    if (!(x >= 0 && x <= 2147483646.)) {
        atomicExch(&s.ctrl->error, 2);
        return 0;
    }
    return int(x + r.open());
}

// One warp per CSR range. Each lane owns one bin count in a register.
// Only nonempty cells enter subsequent passes, including isolated clusters.
template <bool rings, NucleationKernel kernel, bool extended = false>
__global__ void prepare(const Step s, const Regularization* reg, const Chemistry* chem,
                        const Particle* p) {
    int c = tid() / warp, l = lane();
    if (c >= s.nc) return;
    int first = s.off[c], n = s.off[c + 1] - first;
    if (n == 0) return;
    Cell& w = s.cells[c];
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
            v2 += wm * v.norm2();
            s.time[i] = 0;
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
    Table a = s.table[k], b = s.table[k + 1];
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
    if constexpr (extended) return;
    Random rng(s.seed, c, s.step, 0);
    if (!w.major[0]) w.major[0] = 2.5 * s.m.mean11(fmax(1., w.temp));
    w.draws = budget(s, w, 0, 0, w.major[0], rng);
    if (w.draws >= 64 && count >= 128) s.dense[atomicAdd(&s.ctrl->dense, 1)] = c;
}

struct Trial {
    double er, raw;
    bool accepted, form;
};
template <NucleationKernel kernel>
__device__ Trial trial(const Step& s, const Cell& w, int i, int j, double& maxrate, Random& r) {
    if (!s.a.csize[i] || !s.a.csize[j]) return {};
    double cr2 = (s.a.v[i] - s.a.v[j]).norm2();
    double rate = s.rates.rate11(s.m, cr2);
    maxrate = fmax(maxrate, rate);
    if (r.open() * maxrate >= rate) return {};
    double er = .25 * s.m.m1 * cr2;
    double raw = s.rates.probability<kernel>(s.m, er, w.third_body, w.formation) / s.m.weight(1);
    return {er, raw, true, r.test(raw)};
}
__device__ void elastic11(Arrays a, int i, int j, Random& r) {
    Velocity vi = a.v[i], vj = a.v[j], cm = (vi + vj) * .5;
    Velocity u = r.direction() * (.5 * sqrt((vi - vj).norm2()));
    a.v[i] = cm + u;
    a.v[j] = cm - u;
}

// Only equal-weight, distinct monomers can act as the third body.
// One common Bernoulli draw gates both removals and the recoil of M.
template<NucleationKernel kernel>
__device__ void nucleate(const Step& s, int c, int i, int j, double er, Random& r) {
    Cell& w = s.cells[c];
    if (w.available < 3) {
        elastic11(s.a, i, j, r);
        return;
    }
    const Velocity v12 = (s.a.v[i] + s.a.v[j]) * .5;
    auto candidate = [&]() {
        int k;
        do {
            k = s.index(w, 0, r.pick(w.count[0]));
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
            const double u = s.m.m1 * (v12 - s.a.v[l]).norm2() / (3 * d);
            const double z = er / d + u;
            const double weight =
                sqrt(u) * (z + 1. / 3) / (z * z * z) * pow(z / (1 + z), s.m.diss_gamma);
            sum += weight;
            if (r.open() * sum < weight) k = l;
        }
    }
    Velocity vk = s.a.v[k];
    Velocity cm = (v12 * 2. + vk) / 3.;
    double total = er + s.m.D2() + s.m.m1 * (v12 - vk).norm2() / 3;
    double eint = r.bound(total, s.m.D2());
    Velocity u = r.direction() * sqrt((total - eint) / (3 * s.m.m1));
    double weight = s.m.weight(1);
    if (r.test(weight)) {
        s.kill(w, i);
        s.kill(w, j);
        w.available -= 2;
        s.a.v[k] = cm - u * 2.;
    }
    s.add(w, i, cm + u, 2, eint);
    ++s.stats[c].nuc;
    s.samples[c].nuc += weight;
}
__device__ void tally(Counters& stats, int draws, int coll, int clips, double peak) {
    stats.attempts += draws;
    stats.collisions += coll;
    stats.clips += clips;
    stats.peak = fmax(stats.peak, peak);
}
template <NucleationKernel kernel> __global__ void monomers(const Step s) {
    if (tid() >= s.ctrl->active) return;
    int c = s.active[tid()];
    Cell& w = s.cells[c];
    int n = w.count[0];
    if (!w.draws || (w.draws >= 64 && n >= 128)) return;
    Random r(s.seed, c, s.step, 1);
    double major = w.major[0], peak = 0;
    int coll = 0, clips = 0;
    for (int h = 0; h < w.draws; ++h) {
        int x = r.pick(n), y = r.pick(n - 1);
        int i = s.index(w, 0, x), j = s.index(w, 0, y + (y >= x));
        Trial t = trial<kernel>(s, w, i, j, major, r);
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

// Commit the longest conflict-free prefix of a warp of NTC proposals.
// Retry the first conflicting pair, so a particle selected twice is not
// biased out of the distribution. Third-body access is exclusive.
template <NucleationKernel kernel> __global__ __launch_bounds__(128, 5) void dense_monomers(const Step s) {
    __shared__ int owners[block / warp][512];
    int job = tid() / warp, l = lane();
    if (job >= s.ctrl->dense) return;
    int* owner = owners[threadIdx.x / warp];
    int c = s.dense[job];
    Cell& w = s.cells[c];
    int n = w.count[0], draws = w.draws;
    Random r(s.seed, c * warp + l, s.step, 2);
    int coll = 0, clips = 0;
    double major = w.major[0], peak = 0;
    int x = 0, y = 0;
    bool retry = false;
    for (int base = 0; base < draws;) {
        if (l || !retry) {
            x = r.pick(n);
            y = r.pick(n - 1);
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
        Trial t{};
        if (l < width) t = trial<kernel>(s, w, i, j, next, r);
        unsigned stops = __ballot_sync(mask, t.form || next > major);
        int take = stops ? __ffs(stops) : width;
        major = __shfl_sync(mask, next, take - 1);
        retry = !stops && take < 32;
        int ax = __shfl_sync(mask, x, take % 32), ay = __shfl_sync(mask, y, take % 32);
        if (!l) {
            x = ax;
            y = ay;
        }
        if (l < take && t.accepted) {
            ++coll;
            clips += t.raw > 1;
            peak = fmax(peak, t.raw);
            if (!t.form) elastic11(s.a, i, j, r);
        }
        __syncwarp();
        if (l == take - 1 && t.form) nucleate<kernel>(s, c, i, j, t.er, r);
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
}

template<class Material>
__device__ void advance(const Step& s, int c, int i, double until, Random& r, const Material& m) {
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
        dt += log(r.open()) / rate;
        if (dt <= 0) break;
        double available = e - m.removal(n);
        double tr;
        if constexpr (std::is_same_v<Material, Model>) {
            // The last RRK loss can return a cluster to the reversible
            // small-size chain. Its internal mode must be bound on entry.
            const double h = .5 * zeta(n - 1);
            tr = n - 1 == m.three_body_max_size
                     ? available - r.bound_mode(available, m.removal(n - 1), h)
                     : available * r.beta2(h);
        } else {
            tr = available * (n == 2 ? 1. : r.beta2(.5 * zeta(n - 1)));
        }
        Velocity u = r.direction() * sqrt(2 * tr / (s.m.m1 * n * (n - 1)));
        if (r.test(weight)) s.add(s.cells[c], i, v - u * double(n - 1));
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
__device__ void react(const Step& s, int c, int i, int j, int a, int b, double er, bool diss,
                      Random& r) {
    Cell& w = s.cells[c];
    double weight = s.a.cwfac[j], eta = weight / s.a.cwfac[i];
    Velocity cm = (s.a.v[i] * double(a) + s.a.v[j] * double(b)) / double(a + b);
    double e = s.a.ceint[j];
    if (mixed && diss) {
        double pool = er + e - s.m.D2();
        if (r.test(eta)) {
            double tr = r.beta2(2) * pool;
            Velocity u = r.direction() * sqrt(tr / (3 * s.m.m1));
            Velocity dv = r.direction() * sqrt((pool - tr) / s.m.m1);
            s.a.v[i] = cm - u * 2.;
            s.add(w, j, cm + u + dv);
            s.add(w, j, cm + u - dv);
        }
        s.kill(w, j);
        ++s.stats[c].diss;
        return;
    }
    const bool merge =
        mixed ? r.test(s.m.stick(b, er))
              : s.m.coalescence && (!s.m.max_size || a + b <= s.m.max_size) && r.test(s.m.Pcoal);
    if (merge) {
        s.a.v[j] = cm;
        s.a.ceint[j] = e + s.a.ceint[i] + er + s.m.release(a, b);
        s.a.csize[j] = a + b;
        if (r.test(eta)) s.kill(w, i);
        if constexpr (mixed) {
            ++s.stats[c].stick;
            s.samples[c].stick += weight;
        } else {
            ++s.stats[c].coal;
            s.samples[c].coal += weight;
        }
        return;
    }
    if (mixed && s.m.heat_transfer && r.test(1 / s.m.Zc)) {
        ++s.stats[c].heat;
        double pool = er + e;
        // Only the fully nonreactive equipartition experiment has
        // unbounded dimer modes. Reactive dimers stay below threshold.
        if (b == 2 && (s.m.dimer_dissoc || s.m.nucleation || s.m.evaporation)) {
            e = r.bound(pool, s.m.D2());
            er = pool - e;
        } else {
            er = pool * r.beta2(.5 * zeta(b));
            e = pool - er;
        }
        s.a.ceint[j] = e;
    }
    Velocity u = r.direction() * sqrt(2 * er / (s.m.m1 * a * b * (a + b)));
    s.a.v[j] = cm + u * double(a);
    if (r.test(eta)) s.a.v[i] = cm - u * double(b);
}

template <bool mixed, bool rings>
__global__ __launch_bounds__(128, 5) void collisions(const Step s) {
    if (tid() >= s.ctrl->mixed) return;
    int c = s.mixed[tid()];
    Cell& w = s.cells[c];
    Random r(s.seed, c, s.step, mixed ? 3 : 4);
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
            double major = w.major[key];
            if (!major) {
                int a = lower(x), b = lower(y);
                double g =
                    sqrt(8 * kBoltzmann * fmax(1., w.temp) * (1. / a + 1. / b) / (pi * s.m.m1));
                major = 4 * g * s.m.geometric(a, b);
            }
            int draws = budget(s, w, x, y, major, r);
            s.stats[c].attempts += draws;
            for (int h = 0; h < draws; ++h) {
                int u = r.pick(nx), v = r.pick(ny - (x == y));
                int i = s.index(w, x, u), j = s.index(w, y, v + (x == y && v >= u));
                if (!s.a.csize[i] || !s.a.csize[j]) continue;
                double t = s.dt * (h + .5) / draws;
                if constexpr (!mixed) advance(s, c, i, t, r, s.m);
                advance(s, c, j, t, r, s.m);
                int a = mixed ? 1 : s.a.csize[i], b = s.a.csize[j];
                if ((!mixed && a < 2) || b < 2) continue;
                double cr2 = (s.a.v[i] - s.a.v[j]).norm2();
                double rate = s.m.geometric(a, b) * sqrt(cr2);
                double er = .5 * s.m.m1 * a * b / (a + b) * cr2;
                // Keep the geometric rate for the competing channels.
                // When kd exceeds it, only the excess dissociation rate
                // needs extra proposals. No Pd clipping or LB gating.
                double kd =
                    mixed && b == 2 ? rate * w.diss * s.m.diss_shape(er + s.a.ceint[j]) : 0.;
                double envelope = fmax(rate, kd);
                major = fmax(major, envelope);
                double test = r.open() * major;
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

// Extended kinetics has one writer per cell, including the spectator and
// both mode mirrors. All indices refer to the frozen CSR until scatter.
struct ReactionCell {
    const Step& s;
    Particle* p;
    const Chemistry& chem;
    int c;
    Cell& w;
    Random& r;

    // An explicit count of live monomers excludes consumed reactants.
    // The same efficiency multiplies the reverse rate against this species.
    __device__ double eligible(int b) const {
        return w.available - w.carriers - 1 - (b == 1) + chem.m.carrier_efficiency * w.carriers;
    }
    __device__ int spectator(int i, int j, int b) const {
        const Model& m = chem.m;
        const double carriers = m.carrier_efficiency * w.carriers;
        const bool want_carrier = r.open() * eligible(b) < carriers;
        // Rejection is fast in a well populated cell. Bound it for a
        // trace component and finish with a uniform reservoir draw.
        auto valid = [&](int k) {
            return k != i && k != j && s.a.csize[k] &&
                   (p[k].species != m.condensable_species) == want_carrier;
        };
        for (int h = 0; h < 8; ++h) {
            int k = s.index(w, 0, r.pick(w.count[0]));
            if (valid(k)) return k;
        }
        int choice = -1, count = 0;
        for (int h = 0; h < w.count[0]; ++h) {
            int k = s.index(w, 0, h);
            if (valid(k) && !r.pick(++count)) choice = k;
        }
        return choice;
    }

    __device__ void form(int i, int j, int b, double er, Velocity pair_cm) const {
        const Model& m = chem.m;
        const int k = spectator(i, j, b);
        if (k < 0) return;
        const int g = b + 1;
        const auto& third = chem.sp[p[k].species];
        const double mg = g * m.m1, mk = third.mass;
        Velocity cm = center_of_mass(pair_cm, mg, s.a.v[k], mk);
        double outer = .5 * (mg * mk / (mg + mk)) * (pair_cm - s.a.v[k]).norm2();
        Modes modes(third, p[k], s.a.ceint[k]);
        modes.exchange(r, third, outer, 1.5, true);
        const double d = m.removal(g);
        const double pool = er + s.a.ceint[j] + d + outer;
        const double e = r.bound_mode(pool, d, .5 * zeta(g));
        Recoil v(r, cm, mg, mk, pool - e);
        const double weight = m.weight(bin(g));
        // One correlated roulette for all heavier partners. At unit
        // weight every partner is updated in every reaction.
        const double u = r.open();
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

    __device__ void dissociate(int i, int j, int g, Velocity cm, Split split) const {
        const Model& m = chem.m;
        const auto& third = chem.sp[p[i].species];
        Modes modes(third, p[i], s.a.ceint[i]);
        modes.exchange(r, third, split.spectator, 1.5, true);
        Recoil outer(r, cm, g * m.m1, third.mass, split.spectator);
        Recoil inner(r, outer.first, (g - 1) * m.m1, m.m1, split.pair);
        const double u = r.open(), weight = s.a.cwfac[j];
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
        if (b > 1 && (mon ? p[i].species == m.condensable_species && r.test(m.stick(b, er))
                          : m.coalescence && a + b > m.three_body_max_size &&
                            (!m.max_size || a + b <= m.max_size) && r.test(m.Pcoal))) {
            s.a.v[j] = cm;
            s.a.ceint[j] += s.a.ceint[i] + er + m.release(a, b);
            s.a.csize[j] = a + b;
            if (r.test(eta)) {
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
        bool update_i = r.test(eta);
        if (mon) {
            const auto& sp = chem.sp[p[i].species];
            Modes im(sp, p[i], s.a.ceint[i]);
            if (b == 1) {
                const auto& other = chem.sp[p[j].species];
                double shape = 2.5 - .5 * (sp.omega + other.omega);
                Modes jm(other, p[j], s.a.ceint[j]);
                im.exchange(r, sp, er, shape);
                jm.exchange(r, other, er, shape);
                jm.store(p[j], s.a.ceint[j]);
            } else if (m.heat_transfer && r.test(1 / m.Zc)) {
                ++s.stats[c].heat;
                im.exchange(r, sp, er, 2.);
                double pool = er + s.a.ceint[j], h = .5 * zeta(b);
                bool bound = b <= m.three_body_max_size &&
                             (m.nucleation || m.dimer_dissoc || m.evaporation);
                double e = bound ? r.bound_mode(pool, m.removal(b), h) : pool * (1 - r.beta2(h));
                er = pool - e;
                s.a.ceint[j] = e;
            }
            if (update_i) im.store(p[i], s.a.ceint[i]);
        }
        Recoil v(r, cm, ma, mb, er);
        if (update_i) s.a.v[i] = v.first;
        s.a.v[j] = v.second;
    }

    __device__ void encounter(int i, int j, double time, double& major, bool rings) const {
        const Model& m = chem.m;
        if (!s.a.csize[i] || !s.a.csize[j]) return;
        if (s.a.ctier[i]) advance(s, c, i, time, r, m);
        if (s.a.ctier[j]) advance(s, c, j, time, r, m);
        const int a = s.a.csize[i], b = s.a.csize[j];
        const int si = p[i].species, sj = p[j].species;
        const double ma = a * chem.sp[si].mass, mb = b * chem.sp[sj].mass;
        const double cr2 = (s.a.v[i] - s.a.v[j]).norm2();
        const double er = .5 * (ma * mb / (ma + mb)) * cr2;
        const double radius = (a == 1 ? .5 * chem.sp[si].d_ref : m.radius(a)) +
                              (b == 1 ? .5 * chem.sp[sj].d_ref : m.radius(b));
        const double binary_rate = b == 1 ? chem.rate(si, sj, cr2) : pi * radius * radius * sqrt(cr2);
        double kf = 0, kd = 0;
        Split split{};
        if (a == 1 && b < m.three_body_max_size && m.nucleation &&
            (!m.max_size || b < m.max_size) && si == m.condensable_species &&
            sj == m.condensable_species && eligible(b) > 0) {
            // Map the pair energy to the AA kernel. Maxwell E has the
            // same Gamma(3/2) law for all reduced masses. The 1/2 pair
            // symmetry belongs only to the identical A+A encounter.
            double unit = w.factor / s.dt;
            double prob = s.rates.P_dim_raw(s.m, er, unit * eligible(b), w.formation);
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
        const double test = r.open() * major;
        if (kf > 0) s.stats[c].peak = fmax(s.stats[c].peak, kf / major);
        if (test >= rate) return;
        ++s.stats[c].collisions;
        s.samples[c].collisions += rings ? s.a.cwfac[j] : 1.;
        const Velocity cm = center_of_mass(s.a.v[i], ma, s.a.v[j], mb);
        if (test < kf) form(i, j, b, er, cm);
        else if (test < kf + kd) dissociate(i, j, b, cm, split);
        else binary(i, j, a, b, ma, mb, er, cm);
    }
};

__global__ void extended_collisions(const Step s, Particle* p, const Chemistry* chem, bool rings) {
    if (tid() >= s.ctrl->active) return;
    int c = s.active[tid()];
    Cell& w = s.cells[c];
    Random r(s.seed, c, s.step, 7);
    ReactionCell cell{s, p, *chem, c, w, r};
    const Model& m = chem->m;
    const double t = fmax(1., w.temp);
#pragma unroll 1
    for (int x = 0; x < bins; ++x) {
        int nx = w.count[x];
        if (!nx) continue;
#pragma unroll 1
        for (int y = x; y < bins; ++y) {
            int ny = w.count[y];
            if (ny <= (x == y)) continue;
            int key = pair(x, y);
            int a = lower(x), b = lower(y);
            double speed = sqrt(8 * kBoltzmann * t * (1. / a + 1. / b) / (pi * m.m1));
            double estimate = b == 1 ? m.mean11(t) : speed * m.geometric(a, b);
            // Dissociation has an energetic tail even on the first step
            // a bin is occupied. Include its thermal scale in the budget.
            if (!x && y && b <= m.three_body_max_size && m.dimer_dissoc) {
                double kd = 0;
                for (int k = 0; k < ny; ++k) {
                    int g = s.a.csize[s.index(w, y, k)];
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
            const bool singular = !y && m.nucleation_kernel == NucleationKernel::Tce &&
                                  m.kr_b > -1.5 && m.kr_b < 0;
            double major = fmax(4 * estimate, (singular ? .5 : .998) * w.major[key]);
            int draws = budget(s, w, x, y, major, r);
            s.stats[c].attempts += draws;
            for (int h = 0; h < draws; ++h) {
                int u = r.pick(nx), v = r.pick(ny - (x == y));
                int i = s.index(w, x, u), j = s.index(w, y, v + (x == y && v >= u));
                cell.encounter(i, j, s.dt * (h + .5) / draws, major, rings);
            }
            w.major[key] = major;
        }
    }
}

template<bool extended>
__global__ void evaporate(const Step s, const Chemistry* chem) {
    if (tid() >= s.ctrl->mixed) return;
    int c = s.mixed[tid()];
    Cell& w = s.cells[c];
    Random r(s.seed, c, s.step, 5);
#pragma unroll 1
    for (int b = 1; b < bins; ++b)
        for (int k = 0; k < w.count[b]; ++k) {
            int i = s.index(w, b, k);
            if constexpr (extended) advance(s, c, i, s.dt, r, chem->m);
            else advance(s, c, i, s.dt, r, s.m);
        }
}

__global__ void tiers(const Step s) {
    if (tid() >= s.ctrl->mixed) return;
    int c = s.mixed[tid()];
    Cell& w = s.cells[c];
    Random r(s.seed, c, s.step, 6);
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
            int copies = int(ratio) + r.test(ratio - floor(ratio));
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
__global__ void lengths(const Step s, int* count) {
    int c = tid();
    if (c >= s.nc) return;
    int n = s.off[c + 1] - s.off[c];
    count[c] = n ? n + s.cells[c].delta : 0;
}
__global__ void scatter(const Step s, Arrays alt, const Particle* p, Particle* out, int* off) {
    int job = tid() / warp, l = lane();
    if (job >= s.ctrl->active) return;
    int c = s.active[job];
    const Cell& w = s.cells[c];
    int dst = off[c];
    for (int base = s.off[c]; base < s.off[c + 1]; base += 32) {
        int i = base + l, n = 0;
        if (i < s.off[c + 1] && s.a.csize[i]) n = s.m.tiered && s.a.ctier[i] ? s.copies[i] : 1;
        int end = prefix(n);
        if (n) {
            State q = s.a.get(i);
            if (!s.m.tiered) q.ctier = bin(q.csize);
            auto particle = p[i];
            mirror(particle, q.v);
            for (int k = dst + end - n; k < dst + end; ++k) {
                alt.put(k, q);
                out[k] = particle;
            }
        }
        dst += __shfl_sync(mask, end, 31);
    }
    int tail = w.tail;
    for (int j = w.born; j > 0;) {
        int size = (j - 1) % chunk + 1;
        j -= size;
        if (l < size) {
            auto q = s.products[tail + l];
            int k = dst + j + l, b = bin(q.size);
            auto particle = p[q.source];
            mirror(particle, q.v);
            alt.put(k, {q.v, q.eint, s.m.weight(b), q.size, b});
            out[k] = particle;
        }
        tail = s.products[tail].prev;
    }
}
// Saturation makes the scan safe even for pathological clone ratios.
// A failed step cannot scatter or expose out-of-range CSR offsets to an
// already queued successor. size() reports the sticky error to the caller.
struct CappedAdd {
    int cap;
    DSMC_HD int operator()(int a, int b) const { return a > cap - b ? cap + 1 : a + b; }
};
__global__ void finish(const int* count, int* off, int n, Control* ctrl, int cap) {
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
__global__ void measure_cells(Arrays a, const int* off, int nc, Material m, Moments* dst,
                              Sample* sample, double* dimers, const Particle* p,
                              const Chemistry* chem, CarrierMoments* gas) {
    int c = tid() / warp, l = lane();
    if (c >= nc) return;
    Moments z{};
    CarrierMoments bath{};
    double hist = 0, clu_m2 = 0;
    for (int j = off[c]; j < off[c + 1]; j += warp) {
        int i = j + l, b = 0;
        double weight = 0, dimer = 0;
        if (i < off[c + 1]) {
            State q = a.get(i);
            double mass = q.csize * q.cwfac, v2 = q.v.norm2();
            bool carrier = false;
            if constexpr (std::is_same_v<Material, Model>) {
                if (gas && p[i].species != chem->m.condensable_species) {
                    carrier = true;
                    const auto& sp = chem->sp[p[i].species];
                    mass *= sp.mass / m.m1;
                    bath.count += q.cwfac;
                    bath.mass += mass;
                    if (sample) {
                        Modes modes(sp, p[i], q.ceint);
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
    if constexpr (std::is_same_v<Material, Model>) {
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
    Moments& d = dst[c];
    Moments* h = sample ? &sample[c].sums : nullptr;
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
__global__ void station_histogram(Arrays a, const Particle* p, int n, Grid g, bool axial,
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

std::size_t Workspace::per_slot() {
    return 2 * sizeof(State) + (bins + 1) * sizeof(int) + sizeof(double) + sizeof(Product);
}
std::size_t Workspace::per_cell(bool mixture) {
    return sizeof(Cell) + chunk * sizeof(Product) + 4 * sizeof(int) + sizeof(Counters) +
           sizeof(Moments) + sizeof(Sample) + (mixture ? sizeof(CarrierMoments) : 0);
}
std::size_t Workspace::fixed(int cap, int nc, const Model& m, bool mixture) {
    const auto reg_bytes =
        m.nucleation_kernel == NucleationKernel::Regularized ? sizeof(Regularization) : 0;
    return (mixture || m.extended() ? sizeof(Chemistry) : 0) + reg_bytes + scan_bytes(cap, nc) + sizeof(Table) * nt + sizeof(Control) +
           chunk * sizeof(Product) + sizeof(int) + 8192;
}
// Axisymmetric standard gas uses the same FP64 transport, sort and wire
// records, without allocating the chemistry tables or reaction scratch.
void Workspace::allocate_transport(Arena& arena, int n) {
    cap = n;
    for (Arrays* a : {&cur, &alt}) {
        *a = {arena.carve<Velocity>(n), arena.carve<double>(n), arena.carve<double>(n),
              arena.carve<int>(n), arena.carve<int>(n)};
    }
    bytes = scan_bytes(cap, cells);
    temp = arena.carve_bytes(bytes);
}
void Workspace::allocate(Arena& arena, const Model& m, int n, int nc, cudaStream_t stream,
                         int csd_values, const SpeciesTable& gas) {
    model = m;
    if (gas.n > kMaxSpecies || m.condensable_species < 0 || m.condensable_species >= gas.n)
        throw std::runtime_error("cluster: invalid condensable species");
    if (m.tabulated()) model.D2_K = m.D2() / kBoltzmann;
    if (gas.n > 1 || model.extended()) {
        chemistry = arena.carve<Chemistry>(1);
        const Chemistry h(model, gas);
        check(cudaMemcpy(chemistry, &h, sizeof(h), cudaMemcpyHostToDevice));
    }
    if (gas.n > 1) carriers = arena.carve<CarrierMoments>(nc);
    rates = Rates(m);
    cells = nc;
    allocate_transport(arena, n);
    list = arena.carve<int>(size_t(n) * bins);
    copies = arena.carve<int>(n);
    time = arena.carve<double>(n);
    next_off = arena.carve<int>(nc + 1);
    active = arena.carve<int>(nc);
    dense = arena.carve<int>(nc);
    mixed = arena.carve<int>(nc);
    work = arena.carve<Cell>(nc);
    stats = arena.carve<Counters>(nc);
    samples = arena.carve<Sample>(nc);
    if (csd_values) {
        csd = arena.carve<double>(csd_values);
        check(cudaMemsetAsync(csd, 0, sizeof(double) * csd_values, stream));
    }
    moments = arena.carve<Moments>(nc);
    product = arena.carve<Product>(n + chunk * (nc + 1));
    control = arena.carve<Control>(1);
    table = arena.carve<Table>(nt);
    if (m.nucleation_kernel == NucleationKernel::Regularized) {
        reg = arena.carve<Regularization>(1);
        const Regularization normalization(model);
        check(cudaMemcpy(reg, &normalization, sizeof(normalization), cudaMemcpyHostToDevice));
    }
    const bool legacy_cut = m.nucleation_kernel == NucleationKernel::Tce && m.kr_b <= -1.5;
    std::vector<Table> lut(nt);
    for (int k = 0; k < nt; ++k) {
        double t = exp2(k / 64. - 12);
        lut[k] = {!chemistry && m.dimer_dissoc ? diss_scale(m, t) : 0.,
                  legacy_cut ? cutoff_rate(model, t) : 0.};
    }
    check(cudaMemcpyAsync(table, lut.data(), nt * sizeof(Table), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(control, 0, sizeof(Control), stream));
    check(cudaMemsetAsync(stats, 0, nc * sizeof(Counters), stream));
    reset(nc, stream);
    check(cudaStreamSynchronize(stream));
}
void Workspace::reset(int nc, cudaStream_t stream) {
    if (carriers) check(cudaMemsetAsync(carriers, 0, nc * sizeof(CarrierMoments), stream));
    check(cudaMemsetAsync(work, 0, nc * sizeof(Cell), stream));
    check(cudaMemsetAsync(samples, 0, nc * sizeof(Sample), stream));
}
void Workspace::init(const Particle* p, int start, int n, cudaStream_t stream) {
    if (!n) return;
    if (carriers) initialize<true><<<blocks(n), block, 0, stream>>>(cur, p, start, n);
    else initialize<false><<<blocks(n), block, 0, stream>>>(cur, p, start, n);
}
void Workspace::move_box(Particle* p, int n, const Grid& g, const BCParams& bc,
                         const std::array<BCKind, 6>& kinds, double dt, std::uint64_t seed,
                         int step, cudaStream_t stream) const {
    if (!n) return;
    if (carriers)
        flight<true><<<blocks(n), block, 0, stream>>>(cur, p, n, g, bc, kinds, dt, model.m1,
                                                     model.alpha_int, seed, step, chemistry);
    else
        flight<false><<<blocks(n), block, 0, stream>>>(cur, p, n, g, bc, kinds, dt, model.m1,
                                                      model.alpha_int, seed, step, nullptr);
}
void Workspace::gather(const int* perm, int n, cudaStream_t stream) {
    if (n) gather_state<<<blocks(n), block, 0, stream>>>(cur, alt, perm, n);
    std::swap(cur, alt);
}
int Workspace::compact(const Particle* p, Particle* out, int n, int* marks, int* pos,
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
void Workspace::pack(const Particle* p, const int* idx, Particle* dest, int n, const Grid& g,
                     int axis, int side, cudaStream_t stream) {
    if (n)
        pack_state<<<blocks(n), block, 0, stream>>>(cur, p, idx, reinterpret_cast<Wire*>(dest), n,
                                                    g, axis, side);
}
void Workspace::append(Particle* p, int tail, const Particle* src, int n, cudaStream_t stream) {
    if (n)
        unpack<<<blocks(n), block, 0, stream>>>(cur, p, tail, reinterpret_cast<const Wire*>(src),
                                                n);
}
void Workspace::step(Particle*& p, Particle*& out, int*& off, int* count, int nc,
                     const float* fraction, double density, double dt, std::uint64_t seed, int it,
                     cudaStream_t stream, const double* cell_density) {
    if (!nc) return;
    Step s{cur,    off,     {fraction}, work, control, product, list,  copies,
           active, dense,   mixed,    time, stats,   samples, table, model,
           rates,  density, dt,       seed, it,      nc,      cap};
    // Error is sticky across asynchronous steps.
    check(cudaMemsetAsync(control, 0, offsetof(Control, error), stream));
    int teams = blocks(nc * warp);
    auto collide = [&]<bool rings>() {
        if constexpr (rings) s.cell_density = cell_density;
        // Dispatch once per step. No kernel selection or normalization
        // work in the default TCE pair loop.
        auto form = [&]<NucleationKernel kernel>() {
            if (chemistry) {
                prepare<rings, kernel, true><<<teams, block, 0, stream>>>(s, reg, chemistry, p);
                return;
            }
            prepare<rings, kernel><<<teams, block, 0, stream>>>(s, reg, nullptr, nullptr);
            monomers<kernel><<<blocks(nc), block, 0, stream>>>(s);
            dense_monomers<kernel><<<teams, block, 0, stream>>>(s);
        };
        using K = NucleationKernel;
        switch (model.nucleation_kernel) {
        case K::Regularized: form.template operator()<K::Regularized>(); break;
        case K::Cutoff: form.template operator()<K::Cutoff>(); break;
        default: form.template operator()<K::Tce>(); break;
        }
        if (chemistry) {
            extended_collisions<<<blocks(nc), block, 0, stream>>>(s, p, chemistry, rings);
            return;
        }
        collisions<true, rings><<<blocks(nc), block, 0, stream>>>(s);
        collisions<false, rings><<<blocks(nc), block, 0, stream>>>(s);
    };
    if (cell_density) collide.operator()<true>();
    else collide.operator()<false>();
    if (model.evaporation) {
        if (chemistry) evaporate<true><<<blocks(nc), block, 0, stream>>>(s, chemistry);
        else evaporate<false><<<blocks(nc), block, 0, stream>>>(s, nullptr);
    }
    if (model.tiered) tiers<<<blocks(nc), block, 0, stream>>>(s);
    lengths<<<blocks(nc), block, 0, stream>>>(s, count);
    check(cub::DeviceScan::ExclusiveScan(temp, bytes, count, next_off, CappedAdd{cap}, 0, nc,
                                         stream));
    finish<<<1, 1, 0, stream>>>(count, next_off, nc, control, cap);
    scatter<<<teams, block, 0, stream>>>(s, alt, p, out, next_off);
    check(cudaGetLastError());
    std::swap(cur, alt);
    std::swap(p, out);
    std::swap(off, next_off);
}
int Workspace::size(const int* off, int nc, cudaStream_t stream) const {
    int n, err;
    check(cudaMemcpyAsync(&n, off + nc, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&err, &control->error, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (err == 2) throw std::runtime_error("cluster NTC budget overflow: decrease dt");
    if (err || n > cap)
        throw std::runtime_error("cluster capacity exceeded: increase max_particles");
    return n;
}
void Workspace::measure(const int* off, int nc, bool sample, cudaStream_t stream, double* dimers,
                        const Particle* p) {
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
void Workspace::sample_csd(const std::vector<CsdStation>& stations, const Particle* p, int n,
                           const Grid& g, bool axial, bool weighted, cudaStream_t stream) const {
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
void Workspace::bath_state(int n, double* acc, cudaStream_t stream, const Particle* p) const {
    if (carriers && !p) throw std::runtime_error("cluster mixture requires particle species");
    check(cudaMemsetAsync(acc, 0, (carriers ? 6 : 5) * sizeof(double), stream));
    if (!n) return;
    if (carriers) bath_sum<true><<<blocks(n), block, 0, stream>>>(cur, n, acc, p, chemistry);
    else bath_sum<false><<<blocks(n), block, 0, stream>>>(cur, n, acc, nullptr, nullptr);
}
void Workspace::bath_scale(Particle* p, int n, Velocity u, double factor,
                           cudaStream_t stream) const {
    if (n) bath_apply<<<blocks(n), block, 0, stream>>>(cur, p, n, u, factor);
}
void Workspace::accelerate(Particle* p, int n, Velocity dv, cudaStream_t stream) {
    if (n) kick<<<blocks(n), block, 0, stream>>>(cur, p, n, dv);
}
} // namespace dsmc::cluster
