#include "axisymmetry/AxisymmetricDeviceState.cuh"
#include "condensation/ReversibleClusterKinetics.cuh"
#include "kinetics/BinaryCollisions.hpp"
#include <cub/cub.cuh>
#include <stdexcept>

namespace dsmc::axis {
namespace {
using math::Pcg32Generator;
constexpr int block = 128;
int blocks(int n) { return (n + block - 1) / block; }
__device__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
__device__ void mirror(SimulationParticle& p, Velocity v) {
    for (int d = 0; d < 3; ++d)
        p.v[d] = float(v[d]);
}
__device__ double normal(math::Pcg32Generator& rng) { return rng.sampleGaussian(); }
// Sample f(v) proportional to v exp(-(v-u)^2/2), v>0. A normal
// proposal centered on the mode bounds the entire positive tail.
__device__ double flux_speed(math::Pcg32Generator& rng, double u) {
    if (u < -1) {
        // Gamma(2,-1/u) proposal avoids a vanishing rejection efficiency.
        for (;;) {
            double v = log(rng.uniformOpen() * rng.uniformOpen()) / u;
            if (rng.uniformOpen() < exp(-.5 * v * v)) return v;
        }
    }
    double mode = .5 * (u + sqrt(u * u + 4));
    for (;;) {
        double v = mode + normal(rng), t = v / mode;
        if (v > 0 && rng.uniformOpen() < t * exp(1 - t)) return v;
    }
}
__device__ void thermalize(SimulationParticle& p, const SpeciesParameters& sp, math::Pcg32Generator& rng, double T) {
    if (sp.zeta_rot > 0) p.e_rot = -kBoltzmann * T * log(rng.uniformOpen());
    if (sp.zeta_vib > 0) p.e_vib = -kBoltzmann * T * log(rng.uniformOpen());
}
__device__ float inside(double x, double lo, double hi) {
    return fminf(nextafterf(float(hi), float(lo)), fmaxf(float(lo), float(x)));
}

// Keep the FP32 record on the same side of each surface as the FP64
// endpoint. In particular a rounded plane hit must not start inside solid.
__device__ float below(double hi) {
    return nextafterf(float(hi), -INFINITY);
}
__device__ float above(double lo) {
    return nextafterf(float(lo), INFINITY);
}
__device__ void store_position(SimulationParticle& q, const CartesianBlock& g, const AxisymmetricOptions& opts, double x, double r,
                               double vx) {
    const auto& n = opts.nozzle;
    q.x = {inside(x, g.glo[0], g.ghi[0]), inside(r, 0., g.ghi[1]), 0};
    if (x < n.start || (x == n.start && vx < 0)) {
        q.x[0] = fminf(q.x[0], below(n.start));
        if (opts.reservoir_h()) q.x[1] = fminf(q.x[1], below(opts.reservoir_h()));
    } else if (x > n.end || (x == n.end && vx >= 0)) {
        q.x[0] = fmaxf(q.x[0], above(n.end));
    } else {
        q.x[0] = fmaxf(above(n.start), fminf(below(n.end), q.x[0]));
        q.x[1] = fminf(q.x[1], below(n.at(q.x[0])));
    }
}

// Initial positions are stratified by volume. Only a tapered bore needs
// inversion of the clipped annulus integral (once, at initialization).
__device__ void fill_interior(SimulationParticle& q, const CartesianBlock& g, const AxisymmetricOptions& opts, InletSource row, double u,
                              math::Pcg32Generator& rng) {
    const auto& n = opts.nozzle;
    double h = opts.reservoir_h(), lo = row.lo, hi = row.hi;
    double a = g.lo[0], b = row.face == Stagnant ? fmin(g.hi[0], n.start) : g.hi[0];
    auto vol = sections(n, h, a, b, lo, hi);
    double target = u * vol.total(), x;
    if (target < vol.upstream) {
        if (h) hi = fmin(hi, h);
        x = a + target / area(lo, hi);
    } else if (target < vol.upstream + vol.bore) {
        a = fmax(a, n.start);
        b = fmin(b, n.end);
        target -= vol.upstream;
        if (n.slope == 0)
            x = a + target / area(lo, fmin(hi, n.radius));
        else {
            double left = a;
            for (int k = 0; k < 48; ++k) {
                double mid = (left + b) * .5;
                if (bore_volume(n, lo, hi, a, mid) < target)
                    left = mid;
                else
                    b = mid;
            }
            x = b;
        }
        hi = fmin(hi, n.at(x));
    } else {
        x = fmax(a, n.end) + (target - vol.upstream - vol.bore) / area(lo, hi);
    }
    store_position(q, g, opts, x, radius(lo, hi, rng.uniformOpen()), 0);
}

template <bool mixture, class Geometry>
__global__ void fill(SimulationParticle* p, ClusterParticleFields a, int tail, int n, CartesianBlock g,
                     const __grid_constant__ GasMixture gas, Geometry geom,
                     const __grid_constant__ AxisymmetricBuffers buf, std::uint64_t seed, int step) {
    int i = tid();
    if (i >= n) return;
    math::Pcg32Generator rng{}; rng.seed(seed, i, 16ULL * step + 9);
    // Stratify over the cumulative real flux / (fn W), including
    // non-integer particle counts and partially covered annuli.
    double u = (i + rng.uniformOpen()) * buf.rate / n;
    int lo = 0, hi = buf.rows - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (buf.sources[mid].prefix > u)
            hi = mid;
        else
            lo = mid + 1;
    }
    InletSource row = buf.sources[lo];
    int f = row.face;
    constexpr bool interior = std::is_same_v<Geometry, AxisymmetricOptions>;
    const auto& res = buf.gas[f < 0 || (interior && f == Cylinder) ? 0 : f];
    SimulationParticle q{};
    double pick = rng.uniformOpen();
    while (q.species + 1 < gas.n && pick >= res.cdf[q.species])
        ++q.species;
    const auto& sp = gas.sp[q.species];
    double sigma = sqrt(kBoltzmann * res.T / sp.mass);
    Velocity v{};
    for (int d = 0; d < 3; ++d)
        v[d] = res.drift[d] + sigma * normal(rng);
    if constexpr (!interior) q.x[1] = inside(radius(row.lo, row.hi, rng.uniformOpen()), row.lo, row.hi);
    if (f < 0) {
        double prev = lo ? buf.sources[lo - 1].prefix : 0.;
        double t = (u - prev) / (row.prefix - prev);
        if constexpr (interior)
            fill_interior(q, g, geom, row, t, rng);
        else {
            q.x[0] = inside(g.lo[0] + (g.hi[0] - g.lo[0]) * t, g.lo[0], g.hi[0]);
            if (geom.active() && q.x[0] < geom.end && q.x[1] > geom.at(q.x[0]))
                q.flag = deadFlag();
        }
    } else if (interior && f == Cylinder) {
        // Gas at rest: the inward flux has a Rayleigh normal speed.
        // Keep x strictly between the axial faces to identify this port.
        q.x[0] =
            fmaxf(above(g.glo[0]), inside(row.lo + (row.hi - row.lo) * rng.uniformOpen(), row.lo, row.hi));
        if constexpr (interior) q.x[1] = geom.reservoir_h();
        v[1] = -sigma * sqrt(-2 * log(rng.uniformOpen()));
    } else {
        if constexpr (interior) q.x[1] = inside(radius(row.lo, row.hi, rng.uniformOpen()), row.lo, row.hi);
        q.x[0] = f ? g.ghi[0] : g.glo[0];
        double sign = -faceSide(f);
        v[0] = sign * sigma * flux_speed(rng, sign * res.drift[0] / sigma);
    }
    double eint = 0;
    if constexpr (mixture) eint = cluster::sampleThermalModes(q, sp, rng, res.T);
    else thermalize(q, sp, rng, res.T);
    mirror(q, v);
    p[tail + i] = q;
    a.put(tail + i, {v, eint, 1, 1, 0});
}

// Bird 11.4. Rotate only after the straight 3-D leg, including at
// collisions with walls. Crossing r=0 is regular, even for v_theta=0.
__device__ void fly(double& x, double& r, Velocity& v, double t) {
    x += v[0] * t;
    double y = r + v[1] * t, z = v[2] * t;
    r = sqrt(y * y + z * z);
    if (r == 0) {
        v[1] = fabs(v[1]);
        return;
    }
    double c = y / r, s = z / r, vr = v[1];
    v[1] = vr * c + v[2] * s;
    v[2] = v[2] * c - vr * s;
}

// First increasing root of (r+vr*t)^2+(vt*t)^2=(R+dR*t)^2.
// The rationalized form handles near-wall starts and the linear limit.
__device__ double exit_time(double r, Velocity v, double R, double dR) {
    double a = v[1] * v[1] + v[2] * v[2] - dR * dR;
    double b = r * v[1] - R * dR, c = (r - R) * (r + R);
    double disc = b * b - a * c;
    if (disc <= 0 || (a <= 0 && b <= 0)) return INFINITY;
    double root = sqrt(disc);
    return b > 0 ? fmax(0., -c / (b + root)) : (root - b) / a;
}

// Clip the leg to the finite bore before solving its quadratic. Starting
// at the aperture avoids the spurious root of a cone extended past its tip.
constexpr int Bore = 6, Lip = 7, Front = 8;
__device__ void interior_hit(const NozzleGeometry& n, double x, double r, Velocity v, double& t,
                             int& face) {
    double entry = 0;
    if (x <= n.start || x >= n.end) {
        bool left = x <= n.start;
        if (left ? v[0] <= 0 : v[0] >= 0) return;
        double plane = left ? n.start : n.end;
        entry = (plane - x) / v[0];
        if (entry > t) return;
        fly(x, r, v, entry);
        x = plane;
        if (r >= n.at(x)) {
            t = entry;
            face = left ? Front : Lip;
            return;
        }
    }
    double hit = exit_time(r, v, n.at(x), n.slope * v[0]);
    if (hit <= t - entry) {
        double at = x + hit * v[0];
        if (at >= n.start && at <= n.end) {
            t = entry + hit;
            face = Bore;
        }
    }
}

template <bool interior, bool mixture>
__global__ void flight(SimulationParticle* p, ClusterParticleFields a, int n, int fresh, CartesianBlock g, AxisymmetricOptions opts, BoundaryParameters bc,
                       const __grid_constant__ std::array<BoundaryKind, 6> kinds,
                       const __grid_constant__ GasMixture gas, bool weighted, double dt,
                       double alpha, std::uint64_t seed, int step, Count* copies, int* error) {
    int i = tid();
    if (i >= n) return;
    copies[i] = 0;
    SimulationParticle q = p[i];
    if (q.flag) return;
    auto state = a.get(i);
    Velocity v = state.v;
    double x = q.x[0], r = q.x[1], R = g.ghi[1];
    int old = ring(g, r);
    math::Pcg32Generator rng{}; rng.seed(seed, i, 16ULL * step + 10);
    if (i >= n - fresh) {
        // The crossing, rather than the start of the full DSMC step,
        // determines both the source annulus and the free flight time.
        dt *= rng.uniformOpen();
        if (interior && opts.reservoir_h() && x != float(g.glo[0]) && x != float(g.ghi[0])) {
            r = opts.reservoir_h();
            old = source_ring(g, r);
        } else {
            x = v[0] > 0 ? g.glo[0] : g.ghi[0];
        }
    }
    bool periodic = kinds[0] == BoundaryKind::Periodic;
    auto nozzle = opts.nozzle;
    for (int leg = 0; dt > 0; ++leg) {
        if (leg == 64) {
            atomicExch(error, 1);
            return;
        }
        double t = dt;
        int f = -1;
        if (!periodic && v[0] != 0) {
            double tx = ((v[0] > 0 ? g.ghi[0] : g.glo[0]) - x) / v[0];
            if (tx <= t) {
                t = fmax(0., tx);
                f = v[0] > 0;
            }
        }
        double end_r = r + v[1] * t, z = v[2] * t;
        if (end_r * end_r + z * z >= R * R) {
            double tr = exit_time(r, v, R, 0.);
            if (tr <= t) {
                t = tr;
                f = 3;
            }
        }
        if constexpr (interior) {
            interior_hit(nozzle, x, r, v, t, f);
            // The cylinder terminates at the front plane. A leg arriving
            // through the bore can also cross it before the step ends.
            double h = opts.reservoir_h();
            if (h && (x < nozzle.start || x + v[0] * t < nozzle.start)) {
                double tr = exit_time(r, v, h, 0.);
                if (tr <= t && x + v[0] * tr < nozzle.start) return;
            }
        } else if (nozzle.active()) {
            if (x < nozzle.end || (x == nozzle.end && v[0] < 0)) {
                double tn = exit_time(r, v, nozzle.at(x), nozzle.slope * v[0]);
                if (tn <= t && x + tn * v[0] <= nozzle.end) {
                    t = tn;
                    f = Bore;
                }
            } else if (v[0] < 0) {
                double tl = (nozzle.end - x) / v[0];
                if (tl <= t) {
                    double y = r + v[1] * tl, zt = v[2] * tl, lip = nozzle.at(nozzle.end);
                    if (y * y + zt * zt >= lip * lip) {
                        t = tl;
                        f = Lip;
                    } else {
                        double tn = exit_time(r, v, nozzle.at(x), nozzle.slope * v[0]);
                        if (tn >= tl && tn <= t) {
                            t = tn;
                            f = Bore;
                        }
                    }
                }
            }
        }
        fly(x, r, v, t);
        dt -= t;
        if (f < 0) break;

        // Unit normal points into the gas. Wall velocity is tangential.
        Velocity normal_in{}, drift{};
        BoundaryKind kind;
        double T;
        if (f >= Bore) {
            kind = nozzle.wall;
            T = nozzle.T;
            if (f == Bore) {
                r = nozzle.at(x);
                normal_in = Velocity{nozzle.slope, -1, 0} / sqrt(1 + nozzle.slope * nozzle.slope);
            } else {
                x = interior && f == Front ? nozzle.start : nozzle.end;
                normal_in[0] = interior && f == Front ? -1 : 1;
            }
        } else {
            kind = kinds[f];
            T = bc.T[f];
            normal_in[f / 2] = -faceSide(f);
            if (f == 3)
                r = R;
            else
                x = f ? g.ghi[0] : g.glo[0];
            if (kind == BoundaryKind::Inlet) {
                auto port = opts.port[f];
                if (r < port.lo || r > port.hi) {
                    kind = port.wall;
                    T = port.T;
                }
            } else {
                for (int d = 0; d < 3; ++d)
                    drift[d] = bc.vel[f][d];
            }
            if (kind == BoundaryKind::Inlet || kind == BoundaryKind::Outlet) return;
        }
        if (kind == BoundaryKind::WallDiffuse || (kind == BoundaryKind::WallMixed && rng.bernoulli(bc.alpha[f]))) {
            const auto& sp = gas.sp[q.species];
            double scale = sqrt(2 * kBoltzmann * T / (state.csize * sp.mass));
            double vn = scale * sqrt(-log(rng.uniformOpen())), vt = scale * sqrt(-log(rng.uniformOpen()));
            double sn, cs;
            sincospi(2 * rng.uniformOpen(), &sn, &cs);
            v = drift + normal_in * vn + Velocity{-normal_in[1] * cs, normal_in[0] * cs, sn} * vt;
            if constexpr (mixture) {
                if (state.csize == 1) state.ceint = cluster::sampleThermalModes(q, sp, rng, T);
            } else thermalize(q, sp, rng, T);
            if (state.csize > 1)
                state.ceint = cluster::sampleWallInternalEnergy(rng, state.csize, state.ceint, T, alpha);
        } else {
            v -= normal_in * (2 * normal_in.dot(v));
        }
    }
    if (!interior && periodic && g.n_local[0] == g.n_global[0]) {
        double length = g.ghi[0] - g.glo[0];
        x -= length * floor((x - g.glo[0]) / length);
    }
    if constexpr (interior) store_position(q, g, opts, x, r, v[0]);
    else q.x = {periodic && g.n_local[0] != g.n_global[0] ? float(x) : inside(x, g.glo[0], g.ghi[0]),
           inside(r, 0., R), 0};
    state.v = v;
    mirror(q, v);
    p[i] = q;
    a.put(i, state);
    int now = ring(g, q.x[1]);
    double ratio = weighted ? (old + .5) / (now + .5) : 1.;
    copies[i] = Count(ratio) + rng.bernoulli(ratio - floor(ratio));
}

__global__ void scatter(const SimulationParticle* p, SimulationParticle* out, ClusterParticleFields a, ClusterParticleFields b, int n,
                        const Count* copies, const Count* offset, int cap) {
    int i = tid();
    if (i >= n || offset[n - 1] + copies[n - 1] > cap) return;
    for (Count k = offset[i]; k < offset[i] + copies[i]; ++k) {
        out[k] = p[i];
        b.put(k, a.get(i));
    }
}

// Sequential proposals per cell as in the Cartesian NTC kernel. Keep
// center-of-mass and scattering energy in FP64 across successive flights.
template <class Law>
__global__ void ntc(SimulationParticle* p, ClusterParticleFields a, const int* off, int nc, CellSamplingAccumulator* accum,
                    const double* density, const __grid_constant__ GasMixture gas, double dt,
                    std::uint64_t seed, int step, double initial) {
    int c = tid();
    if (c >= nc) return;
    int first = off[c], n = off[c + 1] - first;
    if (n < 2) return;
    math::Pcg32Generator rng{}; rng.seed(seed, c, 16ULL * step + 11);
    double major = accum[c].sigcrmax;
    if (!major) major = initial;
    double expected = .5 * n * (n - 1) * density[c] * dt * major;
    int trials = int(fmin(4. * n, expected + rng.uniformOpen())), accepted = 0;
    for (int k = 0; k < trials; ++k) {
        int ii = rng.uniformIndex(n), jj = rng.uniformIndex(n - 1);
        int i = first + ii, j = first + jj + (jj >= ii);
        auto& pa = p[i];
        auto& pb = p[j];
        const auto& sa = gas.sp[pa.species];
        const auto& sb = gas.sp[pb.species];
        auto sp = pa.species == pb.species ? sa : pairParameters(sa, sb);
        double mr = sp.mass * .5;
        auto va = a.v[i], vb = a.v[j], diff = va - vb;
        double cr2 = diff.normSquared();
        if (cr2 <= 0) continue;
        double rate = sp.referenceCrossSection() * sqrt(cr2) / tgamma(2.5 - sp.omega) *
                      pow(2 * kBoltzmann * sp.t_ref / (mr * cr2), sp.omega - .5);
        major = fmax(major, rate);
        if (!rng.bernoulli(rate / major)) continue;
        if (sa.zeta_rot || sa.zeta_vib || sb.zeta_rot || sb.zeta_vib) {
            float et = .5 * mr * cr2;
            collision::LarsenBorgnakke::exchange(pa, pb, gas, rng, et, sp.omega);
            cr2 = 2. * et / mr;
        }
        Velocity dir;
        if constexpr (std::is_same_v<Law, collision::VariableHardSphere>) {
            dir = rng.sampleUnitDirection();
        } else {
            auto w = diff / sqrt(diff.normSquared());
            auto d = Law::dir(make_float3(w[0], w[1], w[2]), sp, rng);
            dir = {d.x, d.y, d.z};
        }
        dir *= sqrt(fmax(0., cr2) / dir.normSquared());
        double fraction = sb.mass / (sa.mass + sb.mass);
        auto cm = va - diff * fraction;
        a.v[i] = cm + dir * fraction;
        a.v[j] = cm - dir * (1 - fraction);
        mirror(pa, a.v[i]);
        mirror(pb, a.v[j]);
        ++accepted;
    }
    accum[c].sigcrmax = major;
    accum[c].ncoll += accepted;
}

// Optional dense-jet NTC. A warp owns a parent ring, each lane walks
// disjoint equal-volume subcells. Keep the exact n(n-1)/2 pair budget
// within each subcell and share one rate majorant across the ring.
__device__ int lower_bound(const int* keys, int start, int end, int key) {
    while (start < end) {
        int mid = (start + end) / 2;
        if (keys[mid] < key) start = mid + 1;
        else end = mid;
    }
    return start;
}
__global__ void refined_ntc(SimulationParticle* p, ClusterParticleFields a, const int* off, const int* keys, int nc,
                            CellSamplingAccumulator* accum, const double* density, double dt, std::uint64_t seed,
                            int step, double initial, double factor, double exponent,
                            double alpha) {
    int c = tid() / 32, lane = threadIdx.x % 32;
    if (c >= nc) return;
    int begin = off[c], end = off[c + 1], total = end - begin;
    if (total < 2) return;
    int parts = total < 8 ? 1 : total < 32 ? 4 : total < 128 ? 16 : total < 512 ? 64 : 256;
    int stride = 256 / parts;
    double major = accum[c].sigcrmax;
    if (!major) major = initial;
    int accepted = 0;
    math::Pcg32Generator rng{}; rng.seed(seed, 32 * c + lane, 16ULL * step + 11);
    for (int b = lane; b < parts; b += 32) {
        int key = c * 256 + b * stride;
        int start = b ? lower_bound(keys, begin, end, key) : begin;
        int last = b + 1 < parts ? lower_bound(keys, start, end, key + stride) : end;
        int n = last - start;
        if (n < 2) continue;
        double expected = .5 * n * (n - 1) * parts * density[c] * dt * major;
        int trials = int(fmin(4. * n, expected + rng.uniformOpen()));
        for (int k = 0; k < trials; ++k) {
            int u = rng.uniformIndex(n), v = rng.uniformIndex(n - 1);
            int i = start + u, j = start + v + (v >= u);
            auto vi = a.v[i], vj = a.v[j], diff = vi - vj;
            double cr2 = diff.normSquared();
            if (cr2 <= 0) continue;
            double rate = factor * pow(cr2, exponent);
            major = fmax(major, rate);
            if (!rng.bernoulli(rate / major)) continue;
            Velocity dir;
            if (alpha == 1) dir = rng.sampleUnitDirection();
            else {
                SpeciesParameters sp;
                sp.alpha = alpha;
                auto w = diff / sqrt(cr2);
                auto d = collision::VariableSoftSphere::dir(make_float3(w[0], w[1], w[2]), sp, rng);
                dir = {d.x, d.y, d.z};
            }
            auto cm = (vi + vj) * .5;
            auto delta = dir * (.5 * sqrt(cr2 / dir.normSquared()));
            a.v[i] = cm + delta;
            a.v[j] = cm - delta;
            mirror(p[i], a.v[i]);
            mirror(p[j], a.v[j]);
            ++accepted;
        }
    }
    for (int k = 16; k; k /= 2) {
        major = fmax(major, __shfl_xor_sync(0xffffffff, major, k));
        accepted += __shfl_xor_sync(0xffffffff, accepted, k);
    }
    if (!lane) {
        accum[c].sigcrmax = major;
        accum[c].ncoll += accepted;
    }
}

__global__ void measure(const SimulationParticle* p, ClusterParticleFields a, const int* off, int nc,
                        const __grid_constant__ GasMixture gas, AxisymmetricMoments* dst, bool add) {
    int c = tid();
    if (c >= nc) return;
    AxisymmetricMoments m = add ? dst[c] : AxisymmetricMoments{};
    for (int i = off[c]; i < off[c + 1]; ++i) {
        auto& sp = gas.sp[p[i].species];
        auto v = a.v[i];
        ++m.n;
        m.mass += sp.mass;
        m.mv += v * sp.mass;
        for (int d = 0; d < 3; ++d)
            m.mv2[d] += sp.mass * v[d] * v[d];
        m.er += p[i].e_rot;
        m.ev += p[i].e_vib;
        m.zr += sp.zeta_rot;
        m.zv += sp.zeta_vib;
    }
    dst[c] = m;
}
} // namespace

std::size_t AxisymmetricBuffers::scan_storage(int cap) {
    std::size_t size = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, size, (Count*)nullptr, (Count*)nullptr, cap));
    return size;
}

std::size_t AxisymmetricBuffers::storage(int nc, int ny) {
    return (sizeof(double) + 2 * sizeof(AxisymmetricMoments)) * nc + sizeof(InletSource) * 2 * ny + 256;
}
void AxisymmetricBuffers::allocate(DeviceMemoryPool& arena, int cap, int nc, int ny, bool side) {
    density = arena.allocate<double>(nc);
    sources = arena.allocate<InletSource>(2 * ny + side);
    sum = arena.allocate<AxisymmetricMoments>(nc);
    instant = arena.allocate<AxisymmetricMoments>(nc);
    bytes = scan_storage(cap);
    scanTempStorage = arena.allocateBytes(bytes);
}
void inject(SimulationParticle* p, ClusterParticleFields a, int tail, int n, CartesianBlock g, GasMixture gas, AxisymmetricOptions opts,
            const AxisymmetricBuffers& buf, std::uint64_t seed, int step, cudaStream_t stream, bool mixture) {
    if (!n) return;
    auto launch = [&](auto geom) {
        if (mixture)
            fill<true><<<blocks(n), block, 0, stream>>>(p, a, tail, n, g, gas, geom, buf, seed, step);
        else
            fill<false><<<blocks(n), block, 0, stream>>>(p, a, tail, n, g, gas, geom, buf, seed, step);
    };
    if (opts.interior(g.glo[0])) launch(opts);
    else launch(opts.nozzle);
}
int move(SimulationParticle*& p, SimulationParticle*& out, cluster::ClusterSimulationState& state, int n, int fresh, CartesianBlock g,
         AxisymmetricOptions opts, BoundaryParameters bc, std::array<BoundaryKind, 6> kinds, GasMixture gas, bool weighted,
         double dt, std::uint64_t seed, int step, int* send_idx, const AxisymmetricBuffers& buf,
         cudaStream_t stream) {
    if (!n) return 0;
    auto copies = reinterpret_cast<Count*>(send_idx);
    auto pos = copies + n;
    auto error = send_idx + 4 * size_t(n);
    check(cudaMemsetAsync(error, 0, sizeof(int), stream));
    auto launch = [&]<bool interior, bool mixture>() {
        flight<interior, mixture><<<blocks(n), block, 0, stream>>>(
            p, state.cur, n, fresh, g, opts, bc, kinds, gas, weighted, dt, state.model.alpha_int,
            seed, step, copies, error);
    };
    if (opts.interior(g.glo[0])) {
        if (state.carriers) launch.operator()<true, true>();
        else launch.operator()<true, false>();
    } else {
        if (state.carriers) launch.operator()<false, true>();
        else launch.operator()<false, false>();
    }
    auto bytes = buf.bytes;
    check(cub::DeviceScan::ExclusiveSum(buf.scanTempStorage, bytes, copies, pos, n, stream));
    scatter<<<blocks(n), block, 0, stream>>>(p, out, state.cur, state.alt, n, copies, pos,
                                             state.cap);
    Count last, extra;
    int failed;
    check(cudaMemcpyAsync(&last, pos + n - 1, sizeof(Count), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&extra, copies + n - 1, sizeof(Count), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&failed, error, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (failed) throw std::runtime_error("axisymmetric bounce limit exceeded, decrease dt");
    if (last + extra > state.cap) throw std::runtime_error("radial cloning exceeded max_particles");
    std::swap(p, out);
    std::swap(state.cur, state.alt);
    return int(last + extra);
}
void collide(SimulationParticle* p, ClusterParticleFields a, const SimulationDeviceBuffers& sc, int nc, const double* density,
             GasMixture gas, bool vss, double dt, std::uint64_t seed, int step,
             cudaStream_t stream, bool subcells) {
    if (!nc) return;
    auto& sp = gas.sp[0];
    double initial = 2 * sp.referenceCrossSection() * sqrt(16 * kBoltzmann * sp.t_ref / (pi * sp.mass));
    if (subcells) {
        double factor = sp.referenceCrossSection() * pow(4 * kBoltzmann * sp.t_ref / sp.mass, sp.omega - .5) /
                        tgamma(2.5 - sp.omega);
        refined_ntc<<<blocks(32 * nc), block, 0, stream>>>(
            p, a, sc.cell_off, sc.cell_id_s, nc, sc.accum, density, dt, seed, step, initial, factor,
            1. - sp.omega, vss ? sp.alpha : 1.);
    } else if (vss)
        ntc<collision::VariableSoftSphere><<<blocks(nc), block, 0, stream>>>(
            p, a, sc.cell_off, nc, sc.accum, density, gas, dt, seed, step, initial);
    else
        ntc<collision::VariableHardSphere><<<blocks(nc), block, 0, stream>>>(
            p, a, sc.cell_off, nc, sc.accum, density, gas, dt, seed, step, initial);
}
void sample(const SimulationParticle* p, ClusterParticleFields a, const int* off, int nc, GasMixture gas, AxisymmetricMoments* dst,
            bool add, cudaStream_t stream) {
    if (!nc) return;
    measure<<<blocks(nc), block, 0, stream>>>(p, a, off, nc, gas, dst, add);
}
} // namespace dsmc::axis
