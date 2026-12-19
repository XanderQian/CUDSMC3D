// device/kernels.cu — all CUDA kernels + DeviceOps definitions.
//
// CUDA 12.8 device code is limited to C++20; every DeviceOps template is
// explicitly instantiated at the bottom for the collision models used by
// main.cpp's dispatch.
//
// Data movement kernels are hand-written only where they do physics
// (init/emit/move/mark/pack/collide/sample/macro).  Pure data rearrangement
// is delegated to cub with a fixed arena-carved temp:
//   DeviceRadixSort::SortPairs   (cell_id -> perm)   ~ O(N), 4+4B records
//   DeviceSelect::If             dead-particle compaction
//   DeviceScan::ExclusiveSum     cell histogram -> CSR offsets
//   DeviceReduce::Reduce         7-component global diagnostics
//
// RNG: PCG32 — per-use site seeded (seed, seq, offset) so results are
// reproducible; init is a handful of ALU ops (curand_init was a measured
// bottleneck in the previous version of this solver).

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <cstdint>

#include "numerics/PrecisionTypes.hpp"
#include "math/RandomNumberGenerator.hpp"
#include "axisymmetry/AxisymmetricGeometry.hpp"
#include "condensation/ReversibleClusterKinetics.cuh"
#include "kinetics/GasSpecies.hpp"
#include "kinetics/BinaryCollisions.hpp"
#include "mesh/CartesianBlock.hpp"
#include "particles/SimulationParticle.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "multiphase/PointParticleState.hpp"
#include "cuda/GasDynamicsKernels.cuh"

namespace dsmc {

/// Replicated surface table in constant memory.  upload_surf_table()
/// copies the host table here once per solver phase so kernels never take
/// a 64-body argument.
__constant__ SurfTable g_surf;

static void upload_surf_table(const SurfTable& surf, cudaStream_t s) {
    cudaMemcpyToSymbolAsync(g_surf, &surf, sizeof(surf), 0,
                            cudaMemcpyHostToDevice, s);
}

namespace { // ----------------------------------------------------- helpers --

/// Standard normal via Box–Muller.
__device__ inline float gauss(math::Pcg32Generator& rng) {
    const float r  = sqrtf(-2.f * logf(fmaxf(rng.uniform(), 1e-30f)));
    const float th = 6.2831853f * rng.uniform();
    return r * cosf(th);
}

/// Diffuse-wall / half-flux normal speed: sigma*sqrt(-2 ln r) (Rayleigh).
__device__ inline float half_flux_speed(math::Pcg32Generator& rng, float sigma) {
    return sigma * sqrtf(-2.f * logf(fmaxf(rng.uniform(), 1e-30f)));
}

/// Flux-weighted half-Gaussian with drift (inlet normal speed), v > 0.
__device__ inline float flux_normal_sample(math::Pcg32Generator& rng, float u_n, float sigma) {
    const float M = fabsf(u_n) + 3.f * sigma + 1e-30f;
    for (int k = 0; k < 64; ++k) {
        const float v = u_n + sigma * gauss(rng);
        if (v <= 0.f) continue;
        if (v >= M || rng.uniform() < v / M) return v;
    }
    return fmaxf(u_n, sigma);   // tail fallback
}

inline dim3 blocks(Index n, int tpb = 256) {
    return dim3((static_cast<unsigned>(n) + tpb - 1) / tpb);
}

} // anonymous namespace

/// Periodic image shifts along one axis: {-L,0,+L} when the axis is global
/// periodic, else {0}.  Returns the number of shifts written.
__device__ int image_shifts(const CartesianBlock& g, int ax, float* sh) {
    if (g.wrap_face[2*ax] && g.wrap_face[2*ax+1]) {
        const float L = static_cast<float>(g.ghi[ax] - g.glo[ax]);
        sh[0] = -L; sh[1] = 0.f; sh[2] = L;
        return 3;
    }
    sh[0] = 0.f;
    return 1;
}

/// True when `x` lies inside any body (all periodic images considered).
/// Used by init/emit to cull invalid samples.
__device__ bool inside_any_body(const SurfTable& surf, const CartesianBlock& g,
                                const float x[3]) {
    float xs[3], ys[3], zs[3];
    const int nx = image_shifts(g, 0, xs);
    const int ny = image_shifts(g, 1, ys);
    const int nz = image_shifts(g, 2, zs);
    for (std::uint8_t b = 0; b < surf.n; ++b)
        for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < ny; ++iy)
        for (int iz = 0; iz < nz; ++iz) {
            const float xc[3] = {x[0]-xs[ix], x[1]-ys[iy], x[2]-zs[iz]};
            if (surf::level_set(surf.body[b], xc) < 0.f) return true;
        }
    return false;
}

// ------------------------------------------------------------ init kernel --

template<bool mixture>
__global__ void k_init(SimulationParticle* p, Index n, Index ppc, CartesianBlock g,
                       GasMixture gas, float T0,
                       float tx, float ty, float tz, float tgv_u0,
                       std::uint64_t seed) {
    const SurfTable& surf = g_surf;
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    math::Pcg32Generator rng; rng.seed(seed, i, 0);

    Index cc[3];
    g.cell_coords(i / ppc, cc);

    SimulationParticle q{};
    const std::uint8_t sp_i = gas.draw(rng.uniform());
    q.species = sp_i;
    const SpeciesParameters& sp = gas.sp[sp_i];
    const float m = static_cast<float>(sp.mass);
    const float kB = static_cast<float>(kBoltzmann);

    float px, py, pz;
    for (int d = 0; d < 3; ++d)
        q.x[d] = static_cast<VReal>(g.lo[d] + (cc[d] + rng.uniform()) * g.dx[d]);
    px = static_cast<float>(q.x[0]); py = static_cast<float>(q.x[1]);
    pz = static_cast<float>(q.x[2]);

    float Tl = T0;
    float dv[3] = {tx, ty, tz};
    if (tgv_u0 > 0.f) {
        // 3-D Taylor-Green vortex, one period per axis:
        //   u = U0 sin(px)cos(py)cos(pz),  v = -U0 cos(px)sin(py)cos(pz)
        // plus the compressible pressure field folded into T(x) at
        // uniform density:  T = T0 + m u0^2/(16 kB) * [cos 2px + cos 2py]
        //                    * [cos 2pz + 2]
        const float kx = 6.2831853f /
            (static_cast<float>(g.ghi[0]) - static_cast<float>(g.glo[0]));
        const float ky = 6.2831853f /
            (static_cast<float>(g.ghi[1]) - static_cast<float>(g.glo[1]));
        const float kz = 6.2831853f /
            (static_cast<float>(g.ghi[2]) - static_cast<float>(g.glo[2]));
        const float ax = kx * (px - static_cast<float>(g.glo[0]));
        const float ay = ky * (py - static_cast<float>(g.glo[1]));
        const float az = kz * (pz - static_cast<float>(g.glo[2]));
        dv[0] += tgv_u0 * sinf(ax) * cosf(ay) * cosf(az);
        dv[1] -= tgv_u0 * cosf(ax) * sinf(ay) * cosf(az);
        Tl += m * tgv_u0 * tgv_u0 / (16.f * kB) *
              (cosf(2.f*ax) + cosf(2.f*ay)) * (cosf(2.f*az) + 2.f);
    }
    const float kT = kB * Tl;
    const float sigma = sqrtf(kT / m);

    q.v[0] = gauss(rng) * sigma + dv[0];
    q.v[1] = gauss(rng) * sigma + dv[1];
    q.v[2] = gauss(rng) * sigma + dv[2];
    if constexpr (mixture) {
        cluster::sampleThermalModes(q, sp, rng, Tl);
    } else {
        q.e_rot = (sp.zeta_rot > 0)
                  ? static_cast<VReal>(-kT * logf(fmaxf(rng.uniform(), 1e-30f)))
                  : VReal(0);
        q.e_vib = (sp.zeta_vib > 0)
                  ? static_cast<VReal>(-kT * logf(fmaxf(rng.uniform(), 1e-30f)))
                  : VReal(0);
    }
    const float xf[3] = {static_cast<float>(q.x[0]),
                         static_cast<float>(q.x[1]),
                         static_cast<float>(q.x[2])};
    q.flag = inside_any_body(surf, g, xf) ? deadFlag() : 0;
    p[i] = q;
}

// ------------------------------------------------------------ emit kernel --

template<class Composition>
__global__ void k_emit(SimulationParticle* p, Index tail, Index n_emit,
                       const Index* emit_cnt, const Index* emit_off,
                       CartesianBlock g, BoundaryParameters bc, GasMixture gas,
                       float dt,
                       std::uint64_t seed, Index step, const __grid_constant__ Composition flux) {
    const SurfTable& surf = g_surf;
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_emit) return;
    math::Pcg32Generator rng; rng.seed(seed, i, 0x9E37 + static_cast<std::uint64_t>(step));

    // locate which face this emitted id belongs to (linear scan over 6 faces)
    Index f = -1;
    for (Index k = 0; k < 6; ++k)
        if (i >= emit_off[k] && i < emit_off[k] + emit_cnt[k]) { f = k; break; }
    if (f < 0) return;

    const int ax  = static_cast<int>(faceAxis(f));
    const int sgn = faceSide(f);            // +1 hi face, -1 lo face

    SimulationParticle q{};
    constexpr bool mixture = std::is_same_v<Composition, InletVelocityCdf>;
    if constexpr (mixture) {
        const double pick = (rng.nextUInt32() + .5) * 0x1p-32;
        while (q.species + 1 < gas.n && pick >= flux.values[f][q.species]) ++q.species;
    } else q.species = gas.draw(rng.uniform());
    const SpeciesParameters& sp = gas.sp[q.species];
    const float T   = static_cast<float>(bc.T[f]);
    const float sig = sqrtf(static_cast<float>(kBoltzmann) * T /
                            static_cast<float>(sp.mass));
    const float u_n = static_cast<float>(sgn < 0 ? bc.vel[f][ax]
                                                : -bc.vel[f][ax]);

    for (int d = 0; d < 3; ++d) {
        if (d == ax) continue;
        q.x[d] = static_cast<VReal>(g.lo[d] + rng.uniform() * (g.hi[d] - g.lo[d]));
    }
    // a hair inside the domain so locate() resolves the boundary cell
    const float eps = 1e-6f * static_cast<float>(g.dx[ax]);
    q.x[ax] = static_cast<VReal>(sgn < 0 ? g.lo[ax] + eps : g.hi[ax] - eps);

    for (int d = 0; d < 3; ++d)
        q.v[d] = static_cast<VReal>(gauss(rng) * sig + bc.vel[f][d]);
    q.v[ax] = -sgn * flux_normal_sample(rng, u_n, sig);   // inward = -sgn
    // Insertion timing: the particle crosses the face at a uniform-random
    // sub-time within this step, so it starts *outside* the face by
    // v_n*u*dt and the normal move leg carries it in.  Its end-of-step
    // position lands uniformly in [0, v*dt] from the face — an emitted
    // slab that tiles the near-boundary strip with no gap.  (Emitting AT
    // the face leaves the strip [0, v*dt) permanently unpopulated at
    // sample time: the x=0 cells then read ~0.6 n0 with a wake of
    // position-velocity-sorted oscillations downstream.)
    q.x[ax] = static_cast<VReal>(static_cast<float>(q.x[ax]) -
                                 static_cast<float>(q.v[ax]) * dt *
                                 rng.uniform());
    if constexpr (mixture) {
        cluster::sampleThermalModes(q, sp, rng, T);
    } else {
        q.e_rot = (sp.zeta_rot > 0)
                  ? static_cast<VReal>(-kBoltzmann * T *
                                       logf(fmaxf(rng.uniform(), 1e-30f)))
                  : VReal(0);
        q.e_vib = (sp.zeta_vib > 0)
                  ? static_cast<VReal>(-kBoltzmann * T *
                                       logf(fmaxf(rng.uniform(), 1e-30f)))
                  : VReal(0);
    }
    const float xf[3] = {static_cast<float>(q.x[0]),
                         static_cast<float>(q.x[1]),
                         static_cast<float>(q.x[2])};
    q.flag = inside_any_body(surf, g, xf) ? deadFlag() : 0;
    p[tail + i] = q;
}

// ------------------------------------------------------------ move kernel --

__device__ bool interact_face(SimulationParticle& q, std::size_t f, BoundaryKind kind,
                              const CartesianBlock& g, const BoundaryParameters& bc,
                              float sig_w, math::Pcg32Generator& rng) {
    const int ax  = static_cast<int>(faceAxis(f));
    const int sgn = faceSide(f);
    const float plane  = static_cast<float>(sgn < 0 ? g.lo[ax] : g.hi[ax]);
    // mirror position across the face plane: x_new = 2*plane - x
    const float x_refl = 2.f * plane - static_cast<float>(q.x[ax]);

    switch (kind) {
    case BoundaryKind::WallSpecular:
        q.x[ax] = static_cast<VReal>(x_refl);
        q.v[ax] = -q.v[ax];
        break;
    case BoundaryKind::WallDiffuse:
    case BoundaryKind::WallMixed: {
        bool diffuse = kind == BoundaryKind::WallDiffuse;
        if (kind == BoundaryKind::WallMixed)
            diffuse = rng.uniform() < static_cast<float>(bc.alpha[f]);
        q.x[ax] = static_cast<VReal>(x_refl);
        if (diffuse) {
            for (int d = 0; d < 3; ++d) {
                if (d == ax) continue;
                q.v[d] = gauss(rng) * sig_w + static_cast<float>(bc.vel[f][d]);
            }
            q.v[ax] = -sgn * half_flux_speed(rng, sig_w)
                      + static_cast<float>(bc.vel[f][ax]);
            return true;
        } else {
            q.v[ax] = -q.v[ax];
        }
        break;
    }
    case BoundaryKind::Inlet:                     // escape through inlet face
    case BoundaryKind::Outlet:
        q.flag |= deadFlag();
        break;
    case BoundaryKind::Periodic: {   // only when the axis is NOT decomposed
        const float L   = static_cast<float>(g.ghi[ax] - g.glo[ax]);
        const float rel = static_cast<float>(q.x[ax]) -
                          static_cast<float>(g.glo[ax]);
        q.x[ax] = static_cast<VReal>(static_cast<float>(g.glo[ax]) +
                                     rel - L * floorf(rel / L));
        break;
    }
    default: break;                         // Internal: handled by migration
    }
    return false;
}

/// Maxwellian half-flux response at an arbitrary surface normal, in the
/// frame of the moving wall (`vwall` = surface velocity at the contact).
/// diffuse (fraction alpha): resample from a wall-T Maxwellian biased into
/// the +n hemisphere; specular (fraction 1-alpha): mirror reflection.
template<bool clusters>
__device__ bool surface_response(SimulationParticle& q, const float n[3], float alpha,
                                 const float vwall[3], float sig_w,
                                 math::Pcg32Generator& rng) {
    if (rng.uniform() < alpha) {
        // diffuse: tangent components ~ N(0, sigma_w), normal ~ half-flux
        float t1[3], t2[3];
        const float ax = fabsf(n[0]), ay = fabsf(n[1]), az = fabsf(n[2]);
        float ref[3] = {0.f, 0.f, 1.f};
        if constexpr (clusters) {
            // Keep the reference axis away from the normal at flat faces.
            if (az > .9f) { ref[0] = 1.f; ref[2] = 0.f; }
        } else if (ax > ay && ax > az)      { ref[0] = 1.f; ref[2] = 0.f; }
        else if (ay > az)            { ref[1] = 1.f; ref[2] = 0.f; }
        t1[0] = n[1]*ref[2]-n[2]*ref[1]; t1[1] = n[2]*ref[0]-n[0]*ref[2];
        t1[2] = n[0]*ref[1]-n[1]*ref[0];
        const float tl = 1.f/sqrtf(t1[0]*t1[0]+t1[1]*t1[1]+t1[2]*t1[2]+1e-30f);
        t1[0]*=tl; t1[1]*=tl; t1[2]*=tl;
        t2[0] = n[1]*t1[2]-n[2]*t1[1]; t2[1] = n[2]*t1[0]-n[0]*t1[2];
        t2[2] = n[0]*t1[1]-n[1]*t1[0];
        const float vn = half_flux_speed(rng, sig_w);
        const float g1 = gauss(rng)*sig_w, g2 = gauss(rng)*sig_w;
        for (int d = 0; d < 3; ++d)
            q.v[d] = static_cast<VReal>(vwall[d] + vn*n[d] + g1*t1[d] +
                                        g2*t2[d]);
        return true;
    } else {
        // specular: reflect the wall-frame relative velocity about n
        // (n outward from the body surface)
        const float rvx = q.v[0] - vwall[0],
                    rvy = q.v[1] - vwall[1],
                    rvz = q.v[2] - vwall[2];
        const float vn = rvx*n[0] + rvy*n[1] + rvz*n[2];
        for (int d = 0; d < 3; ++d)
            q.v[d] = static_cast<VReal>(static_cast<float>(q.v[d]) -
                                        2.f*vn*n[d]);
    }
    return false;
}

/// Gas->body momentum tally for two-way coupling: adds the impulse
/// dp = m*fn*(v_before - v_after) delivered TO the body and the
/// corresponding angular impulse lever x dp into body_ft[6b..6b+5]
/// (Ns and N m s, accumulated in double; a no-op when body_ft is null).
__device__ void tally_impulse(double* body_ft, int b, float pm,
                              const float v0[3], const float v1[3],
                              const float lever[3]) {
    if (!body_ft) return;
    const double dp[3] = {pm * (v0[0] - v1[0]),
                          pm * (v0[1] - v1[1]),
                          pm * (v0[2] - v1[2])};
    atomicAdd(body_ft + 6*b + 0, dp[0]);
    atomicAdd(body_ft + 6*b + 1, dp[1]);
    atomicAdd(body_ft + 6*b + 2, dp[2]);
    atomicAdd(body_ft + 6*b + 3,
              lever[1]*dp[2] - lever[2]*dp[1]);
    atomicAdd(body_ft + 6*b + 4,
              lever[2]*dp[0] - lever[0]*dp[2]);
    atomicAdd(body_ft + 6*b + 5,
              lever[0]*dp[1] - lever[1]*dp[0]);
}

template<bool clusters, bool mixture = false>
__global__ void k_move(SimulationParticle* p, Index n, float dt, CartesianBlock g,
                       BoundaryParameters bc, std::array<BoundaryKind,6> kinds,
                       GasMixture gas,
                       float fn, double* body_ft,
                       std::uint64_t seed, Index step,
                       cluster::ClusterParticleFields cl, double alpha_int) {
    const SurfTable& surf = g_surf;
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    SimulationParticle q = p[i];
    if (q.flag) return;
    math::Pcg32Generator rng; bool seeded = false;      // seed lazily: only walls need RNG

    const int size = clusters ? cl.csize[i] : 1;
    const float mass = static_cast<float>(gas.sp[q.species].mass) * size;
    const float weight = clusters ? static_cast<float>(cl.cwfac[i]) * fn : fn;
    // Update FP64 state only on contact. A free flight must never round
    // the authoritative velocity through Particle::v.
    auto accommodate = [&](bool diffuse, float T) {
        if constexpr (clusters) {
            for (int d = 0; d < 3; ++d) cl.v[i][d] = q.v[d];
            if constexpr (mixture) {
                if (diffuse && size == 1) {
                    double old = cl.ceint[i];
                    cl.ceint[i] = cluster::sampleThermalModes(q, gas.sp[q.species], rng, T);
                    return (old - cl.ceint[i]) * weight;
                }
            }
            if (diffuse && size > 1) {
                double old = cl.ceint[i];
                cl.ceint[i] = cluster::sampleWallInternalEnergy(rng, size, old, T, alpha_int);
                return (old - cl.ceint[i]) * weight;
            }
        }
        return 0.;
    };

    float x[3] = {static_cast<float>(q.x[0]), static_cast<float>(q.x[1]),
                  static_cast<float>(q.x[2])};
    float v[3] = {static_cast<float>(q.v[0]), static_cast<float>(q.v[1]),
                  static_cast<float>(q.v[2])};

    // geometry tolerance scaled to the cell size (positions are metres,
    // single precision): ~1e-6 of the smallest cell edge
    const float geom_tol = 1e-6f *
        fminf(static_cast<float>(g.dx[0]),
              fminf(static_cast<float>(g.dx[1]),
                    static_cast<float>(g.dx[2])));

    // per-axis image shifts for periodic body images
    float xs[3], ys[3], zs[3];
    const int nx = image_shifts(g, 0, xs);
    const int ny = image_shifts(g, 1, ys);
    const int nz = image_shifts(g, 2, zs);

    // t=0 contact fix-up at step-local time tau: inside a body -> project
    // to the surface; on the surface (within tol) moving inward relative to
    // the wall -> respond immediately.  Both cases are t=0 contacts that
    // ray_entry's root_tol would otherwise miss.  Re-run at each bounce so
    // a moving body that engulfs the particle mid-step is corrected — the
    // body last bounced off (`exclude`) is only handled when strictly
    // inside, matching SPARTA's fix_rigid semantics.
    int exclude = -1;
    auto contact_fixup = [&](float tau) {
        for (std::uint8_t b = 0; b < surf.n; ++b) {
            const ImmersedBody bb = surf::at(surf.body[b], tau);
            for (int ix = 0; ix < nx; ++ix)
            for (int iy = 0; iy < ny; ++iy)
            for (int iz = 0; iz < nz; ++iz) {
                const float xc[3] = {x[0]-xs[ix], x[1]-ys[iy], x[2]-zs[iz]};
                const float lv = surf::level_set(bb, xc);
                if (lv >= geom_tol) continue;            // cleanly outside
                if (static_cast<int>(b) == exclude && lv >= 0.f) continue;
                float xq[3] = {xc[0], xc[1], xc[2]};
                if (lv < -geom_tol) {                    // inside: push out
                    float sp[3];
                    surf::project_to_surface(bb, xc, sp);
                    x[0]=sp[0]+xs[ix]; x[1]=sp[1]+ys[iy]; x[2]=sp[2]+zs[iz];
                    xq[0]=sp[0]; xq[1]=sp[1]; xq[2]=sp[2];
                }
                float nrm[3]; surf::normal(bb, xq, nrm);
                const bool z_ext =
                    static_cast<SurfaceShape>(bb.shape) == SurfaceShape::Circle ||
                    static_cast<SurfaceShape>(bb.shape) == SurfaceShape::Ellipse;
                const float lever[3] = {xq[0]-bb.center[0],
                                        xq[1]-bb.center[1],
                                        z_ext ? 0.f : (xq[2]-bb.center[2])};
                float vwall[3]; surf::wall_velocity(surf.body[b], lever,
                                                    vwall);
                const float rv = (v[0]-vwall[0])*nrm[0] +
                                 (v[1]-vwall[1])*nrm[1] +
                                 (v[2]-vwall[2])*nrm[2];
                if (rv < 0.f) {               // inward rel. wall -> bounce
                    if (!seeded) { rng.seed(seed, i,
                        0xBEEF + static_cast<std::uint64_t>(step));
                        seeded = true; }
                    const float v0[3] = {v[0], v[1], v[2]};
                    // conductive body: emission temperature and the
                    // deposition target both come from the boundary face
                    // under the contact point (body-local material frame)
                    float T_s = surf.body[b].T;
                    int cf = -1; float cw[3] = {0.f, 0.f, 0.f};
                    if (bb.cond_T) {
                        float lq[3];
                        surf::to_local(bb, xq, lq);
                        cf = (bb.cond_dim == 2)
                                 ? surf::cond_edge_at(bb, lq, cw)
                                 : surf::cond_face_at(bb, lq, cw);
                        if (cf >= 0) T_s = surf::cond_face_T(bb, cf, cw);
                    }
                    const float sig_w = sqrtf(static_cast<float>(kBoltzmann)*
                        T_s / mass);
                    bool diffuse = surface_response<clusters>(
                        q, nrm, surf.body[b].alpha, vwall, sig_w, rng);
                    const double heat = accommodate(diffuse, T_s);
                    v[0]=static_cast<float>(q.v[0]);
                    v[1]=static_cast<float>(q.v[1]);
                    v[2]=static_cast<float>(q.v[2]);
                    const float pm = mass * weight;
                    tally_impulse(body_ft, b, pm, v0, v, lever);
                    if (cf >= 0) {
                        // net energy into the solid, wall frame: specular
                        // reflections conserve |v-vw| and deposit nothing
                        const double dE = 0.5 * pm *
                            ((v0[0]-vwall[0])*(v0[0]-vwall[0]) +
                             (v0[1]-vwall[1])*(v0[1]-vwall[1]) +
                             (v0[2]-vwall[2])*(v0[2]-vwall[2]) -
                             (v[0]-vwall[0])*(v[0]-vwall[0]) -
                             (v[1]-vwall[1])*(v[1]-vwall[1]) -
                             (v[2]-vwall[2])*(v[2]-vwall[2]));
                        surf::cond_deposit(bb, cf, cw, dE + heat);
                    }
                }
            }
        }
    };
    contact_fixup(0.f);

    // does any body move?  Static bodies cannot newly engulf a particle,
    // so the per-iteration fix-up is only needed when one does.
    bool any_moving = false;
    for (std::uint8_t b = 0; b < surf.n; ++b)
        if (surf::moves(surf.body[b])) { any_moving = true; break; }

    // bounded multi-bounce walk: faces and bodies compete by hit param.
    // Each iteration consumes seg*t_hit; whatever remains flies free.
    float t_rem = dt;
    for (int iter = 0; iter < 8 && t_rem > 0.f; ++iter) {
        const float tau = dt - t_rem;        // step-local segment start
        if (any_moving) contact_fixup(tau);  // engulf re-check (moving only)
        const float seg[3] = {v[0]*t_rem, v[1]*t_rem, v[2]*t_rem};

        float    t_hit  = 2.f;
        int      h_face = -1;          // face id 0..5 when hit is a face
        int      h_body = -1;          // body index when hit is a body
        float    h_shift[3] = {0.f, 0.f, 0.f};
        float    h_nrm[3]   = {0.f, 0.f, 0.f};

        // ---- physical faces: plane crossing inside the segment ----------
        for (std::size_t f = 0; f < 6; ++f) {
            if (!g.phys_face[f]) continue;
            const int ax  = static_cast<int>(faceAxis(f));
            if (seg[ax] == 0.f) continue;
            // Inlet/outlet faces are one-way: only outward crossings absorb
            // the particle.  Inward crossings occur for particles emitted
            // just outside an inlet face (phase-spread insertion) — the
            // plane must be transparent to them.
            if ((kinds[f] == BoundaryKind::Inlet || kinds[f] == BoundaryKind::Outlet) &&
                seg[ax] * faceSide(f) < 0.f) continue;
            const float plane = static_cast<float>(
                faceSide(f) < 0 ? g.lo[ax] : g.hi[ax]);
            const float t = (plane - x[ax]) / seg[ax];
            if (t > 0.f && t < t_hit && t <= 1.f) {
                t_hit = t; h_face = static_cast<int>(f); h_body = -1;
            }
        }

        // ---- analytic bodies over all periodic images -------------------
        // A stationary particle can still be hit by a moving body (drel is
        // then -vel*t_rem), so the scan runs whenever anything moves.
        if (any_moving || seg[0] != 0.f || seg[1] != 0.f || seg[2] != 0.f) {
            for (std::uint8_t b = 0; b < surf.n; ++b) {
                if (static_cast<int>(b) == exclude) continue;
                const ImmersedBody& body = surf.body[b];
                // moving-boundary entry (Zhang et al. 2019): the centre at
                // the segment start is c(tau); the relative displacement
                // over the remaining segment is seg - vel*t_rem, so the
                // entry problem stays quadratic.  Rotation only alters the
                // level set of non-axisymmetric bodies — for them omega's
                // sweep is added to the reach bound (orientation is frozen
                // per segment: the rigorous swept-quadric solve is a later
                // phase); for spheres/circles it only matters via v_wall.
                const float drel[3] = {seg[0]-body.vel[0]*t_rem,
                                       seg[1]-body.vel[1]*t_rem,
                                       seg[2]-body.vel[2]*t_rem};
                const float drel2 = drel[0]*drel[0]+drel[1]*drel[1]+
                                    drel[2]*drel[2];
                const float omag = sqrtf(body.omega[0]*body.omega[0] +
                                         body.omega[1]*body.omega[1] +
                                         body.omega[2]*body.omega[2]);
                const float sweep = sqrtf(drel2) +
                    omag * body.max_axis * t_rem;
                if (sweep == 0.f) continue;
                const float root_tol =
                    fmaxf(1e-12f, geom_tol / sweep);
                const ImmersedBody bb = surf::at(body, tau);
                for (int ix = 0; ix < nx; ++ix)
                for (int iy = 0; iy < ny; ++iy)
                for (int iz = 0; iz < nz; ++iz) {
                    const float xc[3] = {x[0]-xs[ix], x[1]-ys[iy],
                                         x[2]-zs[iz]};
                    // cheap reject: centre further than reach + radius
                    const float m[3] = {xc[0]-bb.center[0],
                                        xc[1]-bb.center[1],
                                        xc[2]-bb.center[2]};
                    const float reach = sweep + 2.f*body.max_axis;
                    if (m[0]*m[0]+m[1]*m[1]+m[2]*m[2] > reach*reach) continue;
                    float cnrm[3];
                    const float t =
                        surf::ray_entry(bb, xc, drel, root_tol, cnrm);
                    if (t < t_hit) {
                        t_hit = t; h_body = b; h_face = -1;
                        h_shift[0]=xs[ix]; h_shift[1]=ys[iy];
                        h_shift[2]=zs[iz];
                        h_nrm[0]=cnrm[0]; h_nrm[1]=cnrm[1];
                        h_nrm[2]=cnrm[2];
                    }
                }
            }
        }

        if (t_hit > 1.f) break;                      // free flight finishes

        x[0] += seg[0]*t_hit; x[1] += seg[1]*t_hit; x[2] += seg[2]*t_hit;
        t_rem *= 1.f - t_hit;

        if (h_face >= 0) {
            const std::size_t f = static_cast<std::size_t>(h_face);
            const int ax = static_cast<int>(faceAxis(f));
            const BoundaryKind kind = kinds[f];
            if (kind == BoundaryKind::Inlet || kind == BoundaryKind::Outlet) {
                q.flag |= deadFlag();               // escaped
                break;
            }
            // wall: clamp onto the plane then reflect/resample v
            const float plane = static_cast<float>(
                faceSide(f) < 0 ? g.lo[ax] : g.hi[ax]);
            x[ax] = plane;
            if (!seeded) { rng.seed(seed, i, 0xBEEF +
                static_cast<std::uint64_t>(step)); seeded = true; }
            q.x[0]=static_cast<VReal>(x[0]); q.x[1]=static_cast<VReal>(x[1]);
            q.x[2]=static_cast<VReal>(x[2]);
            q.v[0]=static_cast<VReal>(v[0]); q.v[1]=static_cast<VReal>(v[1]);
            q.v[2]=static_cast<VReal>(v[2]);
            const float sig_w = sqrtf(static_cast<float>(kBoltzmann) *
                static_cast<float>(bc.T[f]) / mass);
            bool diffuse = interact_face(q, f, kind, g, bc, sig_w, rng);
            if constexpr (clusters) {
                if (diffuse) accommodate(true, bc.T[f]);
                else cl.v[i][ax] = -cl.v[i][ax];
            }
            x[ax] = static_cast<float>(q.x[ax]);     // 2*plane - x applied
            v[0]=static_cast<float>(q.v[0]); v[1]=static_cast<float>(q.v[1]);
            v[2]=static_cast<float>(q.v[2]);
            exclude = -1;             // wall contact re-arms all bodies
        } else {
            // body contact at tau_c = dt - t_rem (after the update above):
            // centre/normal/lever are evaluated on the body state at the
            // impact instant, and the wall model acts in the moving frame.
            const ImmersedBody& body = surf.body[h_body];
            const ImmersedBody bb = surf::at(body, dt - t_rem);
            const float xc[3] = {x[0]-h_shift[0], x[1]-h_shift[1],
                                 x[2]-h_shift[2]};
            float nrm[3] = {h_nrm[0], h_nrm[1], h_nrm[2]};
            if (static_cast<SurfaceShape>(body.shape) != SurfaceShape::Stl)
                surf::normal(bb, xc, nrm);
            const bool z_ext =
                static_cast<SurfaceShape>(body.shape) == SurfaceShape::Circle ||
                static_cast<SurfaceShape>(body.shape) == SurfaceShape::Ellipse;
            const float lever[3] = {xc[0]-bb.center[0],
                                    xc[1]-bb.center[1],
                                    z_ext ? 0.f : (xc[2]-bb.center[2])};
            float vwall[3]; surf::wall_velocity(body, lever, vwall);
            if (!seeded) { rng.seed(seed, i, 0xBEEF +
                static_cast<std::uint64_t>(step)); seeded = true; }
            const float v0[3] = {v[0], v[1], v[2]};
            // conductive body: local surface temperature + deposition
            // face under the contact point (body-local material frame)
            float T_s = body.T;
            int cf = -1; float cw[3] = {0.f, 0.f, 0.f};
            if (bb.cond_T) {
                float lq[3];
                surf::to_local(bb, xc, lq);
                cf = (bb.cond_dim == 2)
                         ? surf::cond_edge_at(bb, lq, cw)
                         : surf::cond_face_at(bb, lq, cw);
                if (cf >= 0) T_s = surf::cond_face_T(bb, cf, cw);
            }
            const float sig_w = sqrtf(static_cast<float>(kBoltzmann) *
                T_s / mass);
            bool diffuse = surface_response<clusters>(
                q, nrm, body.alpha, vwall, sig_w, rng);
            const double heat = accommodate(diffuse, T_s);
            v[0]=static_cast<float>(q.v[0]); v[1]=static_cast<float>(q.v[1]);
            v[2]=static_cast<float>(q.v[2]);
            const float pm = mass * weight;
            tally_impulse(body_ft, h_body, pm, v0, v, lever);
            if (cf >= 0) {
                const double dE = 0.5 * pm *
                    ((v0[0]-vwall[0])*(v0[0]-vwall[0]) +
                     (v0[1]-vwall[1])*(v0[1]-vwall[1]) +
                     (v0[2]-vwall[2])*(v0[2]-vwall[2]) -
                     (v[0]-vwall[0])*(v[0]-vwall[0]) -
                     (v[1]-vwall[1])*(v[1]-vwall[1]) -
                     (v[2]-vwall[2])*(v[2]-vwall[2]));
                surf::cond_deposit(bb, cf, cw, dE + heat);
            }
            exclude = h_body;
            // nudge off the surface so the next segment cannot re-hit
            x[0] += nrm[0]*geom_tol; x[1] += nrm[1]*geom_tol;
            x[2] += nrm[2]*geom_tol;
        }
    }
    // leftover flight after the last contact (or the whole step when the
    // segment was free): x += v * t_rem
    if (!(q.flag & deadFlag()))
        for (int d = 0; d < 3; ++d) x[d] += v[d] * t_rem;
    for (int d = 0; d < 3; ++d) {
        q.x[d] = static_cast<VReal>(x[d]);
        q.v[d] = static_cast<VReal>(v[d]);
    }
    p[i] = q;
}

// ------------------------------------------------- migration kernels -------

/// Mark migrants along ONE axis: atomic counters build the lo/hi index
/// lists.  Particles flagged by an earlier axis pass are skipped — this is
/// what makes corner crossings hop axis-by-axis instead of duplicating.
__global__ void k_mark(SimulationParticle* p, Index n, CartesianBlock g, int axis, Index cap,
                       Index* send_idx, Index* send_cnt) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    SimulationParticle q = p[i];
    if (q.flag) return;
    const float x = static_cast<float>(q.x[axis]);
    int side = -1;
    if      (x <  static_cast<float>(g.lo[axis])) side = 0;
    else if (x >= static_cast<float>(g.hi[axis])) side = 1;
    if (side < 0) return;
    const int f = 2 * axis + side;
    if (g.phys_face[f]) {
        // Live particle outside a physical face: it escaped the domain
        // (the move leg catches clean crossings; anything left here is a
        // float-rounding or corner-hop edge case).  Mark it dead so the
        // compaction drops it — otherwise locate() fails at sort time and
        // the particle is clamped into the LAST cell forever.
        p[i].flag = q.flag | deadFlag();
        return;
    }
    const Index slot = atomicAdd(&send_cnt[f], 1);
    send_idx[static_cast<std::size_t>(f) * cap + slot] = i;
    p[i].flag = q.flag | sentFlag(axis, side);
}

__global__ void k_pack(const SimulationParticle* p, const Index* idx, SimulationParticle* buf,
                       Index n, CartesianBlock g, int axis, int side) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    SimulationParticle q = p[idx[i]];
    q.flag = 0;                         // arrives at the destination clean
    const int f = 2 * axis + side;
    if (g.wrap_face[f]) {
        const float L   = static_cast<float>(g.ghi[axis] - g.glo[axis]);
        const float rel = static_cast<float>(q.x[axis]) -
                          static_cast<float>(g.glo[axis]);
        q.x[axis] = static_cast<VReal>(static_cast<float>(g.glo[axis]) +
                                       rel - L * floorf(rel / L));
    }
    buf[i] = q;
}

__global__ void k_append(SimulationParticle* p, Index tail,
                         const SimulationParticle* src, Index n) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[tail + i] = src[i];
}

// ------------------------------------------------------ sort by cell -------

__global__ void k_cell_id(const SimulationParticle* p, Index n, CartesianBlock g,
                          const Index* amr_nodes, Index n_active_cells,
                          bool is_2d, Index* cell_id) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Index c = locate_amr(g, amr_nodes, is_2d, p[i].x);
    if (c < 0 || c >= n_active_cells) c = n_active_cells - 1;
    cell_id[i] = c;
}

// Use precisely the same radial bin as the flight/weight transition.
// A float rounding at the upper x edge must never change the ring.
template<bool compact>
__global__ void k_ring_id(const SimulationParticle* p, Index n, CartesianBlock g, Index* cell_id, bool subcells,
                          const Index* ids) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto& x = p[i].x;
    int ix = int(floor((x[0] - g.lo[0])*g.inv_dx[0]));
    int j = axis::ring(g, x[1]);
    int id = min(max(0, ix), g.n_local[0]-1) + g.n_local[0]*j;
    if constexpr (compact) {
        id = ids[id];
        // A solid cell has no CSR slot. Fail before histogramming an
        // invalid index, including in release builds.
        if (id < 0) __trap();
    } else if (subcells) {
        // Interleave four bits of x and squared radius. Each prefix
        // partitions a ring into equal-volume collision subcells.
        double r = x[1]*g.inv_dx[1];
        int u = min(15,max(0,int(16*((x[0]-g.lo[0])*g.inv_dx[0]-ix))));
        int v = min(15,max(0,int(16*((r-j)*(r+j)/(2*j+1)))));
        #pragma unroll
        for (int bit = 3; bit >= 0; --bit)
            id = 4*id + 2*((u >> bit)&1) + ((v >> bit)&1);
    }
    cell_id[i] = id;
}

__global__ void k_seq(Index* perm, Index n) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) perm[i] = i;
}

__global__ void k_gather(const SimulationParticle* p, const Index* perm, SimulationParticle* out,
                         Index n) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = p[perm[i]];
}

template<bool subcells> __global__ void k_hist(const Index* cell_id_sorted, Index n, Index* cnt) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&cnt[cell_id_sorted[i] >> (subcells ? 8 : 0)], 1);
}

/// Per-axis slab weights for the load balancer: one thread per active cell
/// (AMR leaf or root cell) adds (cell_cnt[c] + extra) into the GLOBAL
/// column sums wx[i0+cx], wy[i0+cy], wz[i0+cz].  Runs once per balance
/// tick — per-cell (not per-particle) atomics, bounded by n_active.
template<bool compact>
__global__ void k_axis_weights(const Index* cell_cnt, const OctreeLeaf* leaves,
                               Index n_active, bool amr, float extra,
                               CartesianBlock g, double* wx, double* wy, double* wz, const Index* roots) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_active) return;
    const Index rc = compact ? roots[c] : amr ? leaves[c].root_cell : c;
    Index cc[3]; g.cell_coords(rc, cc);
    const double w = static_cast<double>(cell_cnt[c]) + extra;
    atomicAdd(wx + g.i0[0] + cc[0], w);
    atomicAdd(wy + g.i0[1] + cc[1], w);
    atomicAdd(wz + g.i0[2] + cc[2], w);
}

// ------------------------------------------------------------ collide ------

struct KeepAlive {
    __device__ bool operator()(const SimulationParticle& q) const { return q.flag == 0; }
};

template <class Coll>
__global__ void k_collide(SimulationParticle* p, const Index* cell_off, Index n_cells,
                          CellSamplingAccumulator* accum, GasMixture gas, float fn,
                          float dt, float inv_vol, float sigcr_floor,
                          const float* flow_frac,
                          std::uint64_t seed, Index step) {
    const Index cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= n_cells) return;

    const Index beg = cell_off[cell];
    const Index N   = cell_off[cell + 1] - beg;
    if (N < 2) return;
    // A shallow cut cell whose sub-samples all fell inside the body can
    // still hold particles that entered the true geometric corner; floor
    // ff at 1/64 so their collisions are not silently skipped.
    const float ff = fmaxf(flow_frac[cell], 1.f / 64.f);
    const float inv_v = inv_vol / ff;      // NTC uses the FLOW volume

    math::Pcg32Generator rng; rng.seed(seed, cell, 0xC011 + static_cast<std::uint64_t>(step));

    float emax = static_cast<float>(accum[cell].sigcrmax);
    if (emax <= 0.f) emax = sigcr_floor;

    const float nsel_f = 0.5f * N * N * fn * emax * dt * inv_v;
    Index nsel = static_cast<Index>(fminf(nsel_f, static_cast<float>(4 * N)));
    if (nsel < 4 * N && rng.uniform() < nsel_f - static_cast<float>(nsel))
        ++nsel;                                             // stochastic round

    Index ncoll = 0;
    for (Index t = 0; t < nsel; ++t) {
        const Index i = beg + static_cast<Index>(rng.uniform() * N);
        Index j = beg + static_cast<Index>(rng.uniform() * N);
        if (i == j) continue;
        SimulationParticle& a = p[i];
        SimulationParticle& b = p[j];

        // pair collision parameters (unlike-particle mixing)
        const SpeciesParameters spp = (a.species == b.species)
            ? gas.sp[a.species] : pairParameters(gas.sp[a.species],
                                             gas.sp[b.species]);
        const float mr   = static_cast<float>(spp.mass) * 0.5f;
        const float c2kT = 2.f * static_cast<float>(kBoltzmann) *
                           static_cast<float>(spp.t_ref) / mr;
        const float sref = static_cast<float>(spp.referenceCrossSection());
        const float lg   = 1.f / tgammaf(2.5f - static_cast<float>(spp.omega));

        const float dxv = a.v[0] - b.v[0];
        const float dyv = a.v[1] - b.v[1];
        const float dzv = a.v[2] - b.v[2];
        const float cr2 = dxv*dxv + dyv*dyv + dzv*dzv;
        const float cr  = sqrtf(cr2);

        // sigma_T*c_r for this pair; clamp so a denormal cr2 can never
        // push sigcr to inf (inf would poison the running emax and turn
        // every later acceptance ratio into NaN)
        const float sigcr = fminf(sref * lg * powf(c2kT / (cr2 + 1e-30f),
                                             static_cast<float>(spp.omega) - 0.5f) * cr,
                                  3.0e38f);
        if (sigcr > emax) emax = sigcr;
        if (rng.uniform() > sigcr / emax) continue;

        // --- accepted: LB internal exchange then scatter ---------------
        float e_tr = 0.5f * mr * cr2;
        Coll::Internal::exchange(a, b, gas, rng, e_tr,
                                 static_cast<float>(spp.omega));
        e_tr = fmaxf(e_tr, 0.f);

        const float crp  = sqrtf(2.f * e_tr / mr);   // post-coll |c_r|
        float3 w = (cr > 0.f) ? make_float3(dxv / cr, dyv / cr, dzv / cr)
                            : make_float3(1.f, 0.f, 0.f);
        const float3 u = Coll::Scattering::dir(w, spp, rng);

        const float vcx = 0.5f * (a.v[0] + b.v[0]);
        const float vcy = 0.5f * (a.v[1] + b.v[1]);
        const float vcz = 0.5f * (a.v[2] + b.v[2]);
        a.v[0] = vcx + 0.5f * crp * u.x;
        a.v[1] = vcy + 0.5f * crp * u.y;
        a.v[2] = vcz + 0.5f * crp * u.z;
        b.v[0] = vcx - 0.5f * crp * u.x;
        b.v[1] = vcy - 0.5f * crp * u.y;
        b.v[2] = vcz - 0.5f * crp * u.z;
        ++ncoll;
    }

    if (emax > static_cast<float>(accum[cell].sigcrmax))
        accum[cell].sigcrmax = emax;               // single thread owns cell
    accum[cell].ncoll += ncoll;
}

// ------------------------------------------------------------- sampling ----

/// One thread per cell reduces its CSR range in registers — the sorted
/// layout makes per-particle global atomics unnecessary.
__global__ void k_sample(const SimulationParticle* p, const Index* cell_off,
                         Index n_cells, CellSamplingAccumulator* accum) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    const Index beg = cell_off[c], end = cell_off[c + 1];

    double n = 0, sx = 0, sy = 0, sz = 0, s2 = 0, er = 0, ev = 0;
    for (Index i = beg; i < end; ++i) {
        const SimulationParticle& q = p[i];
        n  += 1.0;
        sx += q.v[0]; sy += q.v[1]; sz += q.v[2];
        s2 += static_cast<double>(q.v.normSquared());
        er += q.e_rot; ev += q.e_vib;
    }
    if (n <= 0) return;
    CellSamplingAccumulator& a = accum[c];
    a.n += n;
    a.vsum[0] += sx; a.vsum[1] += sy; a.vsum[2] += sz;
    a.v2sum += s2; a.esum_rot += er; a.esum_vib += ev;
}

/// Cut-cell flow fraction: per cell, the fraction of 4^3 sub-samples lying
/// OUTSIDE every surface body (including periodic images).  Written once at
/// init and again after any body moves; k_collide/k_macro consume it as the
/// effective cell volume.
__global__ void k_flow_frac(float* ff, CartesianBlock g) {
    const SurfTable& surf = g_surf;
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= g.n_cells) return;
    if (surf.n == 0) { ff[c] = 1.f; return; }
    Index cc[3]; g.cell_coords(c, cc);
    const float x0[3] = {
        static_cast<float>(g.lo[0]) + cc[0] * static_cast<float>(g.dx[0]),
        static_cast<float>(g.lo[1]) + cc[1] * static_cast<float>(g.dx[1]),
        static_cast<float>(g.lo[2]) + cc[2] * static_cast<float>(g.dx[2])};
    int inside = 0;
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) {
                const float p[3] = {
                    x0[0] + (i + 0.5f) * static_cast<float>(g.dx[0]) * 0.25f,
                    x0[1] + (j + 0.5f) * static_cast<float>(g.dx[1]) * 0.25f,
                    x0[2] + (k + 0.5f) * static_cast<float>(g.dx[2]) * 0.25f};
                if (inside_any_body(surf, g, p)) ++inside;
            }
    ff[c] = 1.f - static_cast<float>(inside) * (1.f / 64.f);
}

__global__ void k_macro(CellSamplingAccumulator* accum, Real* fields, Index n_cells,
                        float fn, float vol, float mass, float zr, float zv,
                        Index nsamp, const float* flow_frac) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    CellSamplingAccumulator& a = accum[c];
    const Real nb = a.n / static_cast<Real>(nsamp);   // mean sim-particle count
    Real* F = fields + static_cast<std::size_t>(c) * macroscopicFieldCount;
    const Real ff = (nb >= 1e-9)
        ? static_cast<Real>(fmaxf(flow_frac[c], 1.f / 64.f))
        : static_cast<Real>(flow_frac[c]);
    const Real v_eff = vol * ff;
    if (nb < 1e-9 || v_eff <= 0.0) {
        for (int k = 0; k < macroscopicFieldCount; ++k) F[k] = 0;
    } else {
        const Real dens = nb * fn / v_eff;
        const Real ux = a.vsum[0] / a.n, uy = a.vsum[1] / a.n,
                   uz = a.vsum[2] / a.n;
        const Real u2 = ux * ux + uy * uy + uz * uz;
        const Real Tt = mass * (a.v2sum / a.n - u2) / (3.0 * kBoltzmann);
        const Real Tr = (zr > 0) ? 2.0 * (a.esum_rot / a.n) / (zr * kBoltzmann)
                                 : 0.0;
        const Real Tv = (zv > 0) ? 2.0 * (a.esum_vib / a.n) / (zv * kBoltzmann)
                                 : 0.0;
        F[0] = dens; F[1] = Tt; F[2] = ux; F[3] = uy; F[4] = uz;
        F[5] = Tr;   F[6] = Tv; F[7] = a.ncoll;
    }
    // reset sample window (keep sigcrmax — a running estimate)
    a.n = 0; a.vsum[0] = a.vsum[1] = a.vsum[2] = 0;
    a.v2sum = 0; a.esum_rot = 0; a.esum_vib = 0; a.ncoll = 0;
}

// ------------------------------------------------- point-particle coupling --

/// Per-cell sampled gas state for the point-particle force path, one
/// thread per cell over its CSR range (sorted array).  Mirrors SPARTA
/// fix_point_particle::sample_gas_cell_state + compute_cell_transport:
/// two-pass moments (peculiar T and the real-J thermal reservoir),
/// equipartition split fractions, and Wilke-mixture VSS transport
/// properties used by the analytic Singh/GSS closures.
__global__ void k_pp_cellstate(const SimulationParticle* p, const Index* cell_off,
                               Index n_cells, CartesianBlock g, GasMixture gas,
                               float fn, const float* flow_frac,
                               pp::GasCellMoments* out) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    pp::GasCellMoments s{};
    const Index beg = cell_off[c], end = cell_off[c + 1];
    const double vol = static_cast<double>(g.cell_vol) *
                       static_cast<double>(fmaxf(flow_frac[c], 1.f / 64.f));
    double nsp[maxSpeciesCount] = {};
    double sm = 0, smv[3] = {0, 0, 0};
    int cnt = 0;
    for (Index i = beg; i < end; ++i) {
        const SimulationParticle& q = p[i];
        const double m = gas.sp[q.species].mass;
        nsp[q.species] += 1.0;
        sm += m;
        smv[0] += m * q.v[0]; smv[1] += m * q.v[1]; smv[2] += m * q.v[2];
        ++cnt;
    }
    if (cnt <= 0 || sm <= 0 || vol <= 0) { out[c] = s; return; }
    s.n = cnt;
    s.mmean = sm / cnt;
    s.u[0] = smv[0]/sm; s.u[1] = smv[1]/sm; s.u[2] = smv[2]/sm;

    // second pass: peculiar thermal energy (cancellation-safe), real-J
    // rotational pool, equipartition split fractions
    double et2 = 0, ser = 0, swth = 0, swrot = 0;
    for (Index i = beg; i < end; ++i) {
        const SimulationParticle& q = p[i];
        const double m = gas.sp[q.species].mass;
        const double dx = q.v[0] - s.u[0], dy = q.v[1] - s.u[1],
                     dz = q.v[2] - s.u[2];
        et2 += m * (dx*dx + dy*dy + dz*dz);
        ser += q.e_rot;
        const double kdof = gas.sp[q.species].zeta_rot;
        swth  += 3.0 / (3.0 + kdof);
        swrot += kdof / (3.0 + kdof);
    }
    s.temp   = et2 / (3.0 * cnt * kBoltzmann);
    s.etr    = 0.5 * et2 * fn;
    s.erot   = ser * fn;
    s.real_mass = sm * fn;
    s.rho    = s.real_mass / vol;
    s.frac_th  = swth / cnt;
    s.frac_rot = swrot / cnt;

    const double T = s.temp;
    if (T > 0) {
        const int nsp_g = gas.n;
        double y[maxSpeciesCount], muk[maxSpeciesCount], kk[maxSpeciesCount],
               nrho[maxSpeciesCount];
        double ntot = 0;
        for (int k = 0; k < nsp_g; ++k) {
            nrho[k] = nsp[k] * fn / vol;
            s.nrho[k] = nrho[k];
            ntot += nrho[k];
        }
        double wmix = 0, cpmix = 0;
        for (int k = 0; k < nsp_g; ++k) {
            const SpeciesParameters& sp = gas.sp[k];
            y[k] = nrho[k] / ntot;
            const double muref =
                15.0 * sqrt(M_PI * sp.mass * kBoltzmann * sp.t_ref) /
                (2.0 * M_PI * sp.d_ref * sp.d_ref *
                 (5.0 - 2.0*sp.omega) * (7.0 - 2.0*sp.omega));
            muk[k] = muref * pow(T / sp.t_ref, sp.omega);
            const double cpk = 0.5 * (5.0 + sp.zeta_rot) * kBoltzmann /
                               sp.mass;
            kk[k] = (cpk + 1.25 * kBoltzmann / sp.mass) * muk[k];
            wmix  += y[k] * sp.omega;
            cpmix += y[k] * sp.mass / s.mmean * cpk;
        }
        double mu = 0, kappa = 0;
        for (int k = 0; k < nsp_g; ++k) {
            double phik = 0, akk = 0;
            for (int l = 0; l < nsp_g; ++l) {
                const double mratio = gas.sp[l].mass / gas.sp[k].mass;
                const double mr14 = pow(mratio, 0.25);
                const double den = sqrt(8.0 * (1.0 + 1.0/mratio));
                double f = (1.0 + sqrt(muk[k]/muk[l]) * mr14) / den;
                phik += y[l] * f * f;
                f = (1.0 + sqrt(kk[k]/kk[l]) * mr14) / den;
                akk += y[l] * f * f;
            }
            mu    += y[k] * muk[k] / phik;
            kappa += y[k] * kk[k]  / akk;
        }
        s.mu = mu; s.kappa = kappa; s.wmix = wmix; s.cpmix = cpmix;
        s.rsp = kBoltzmann / s.mmean;
        const double cv = cpmix - s.rsp;
        s.gamma_mix = (cv > 0) ? cpmix / cv : 5.0/3.0;
        s.prandtl = (kappa > 0) ? cpmix * mu / kappa : 0.0;
        // Bird eq. 4.77 mixture mean free path
        double lam = 0;
        for (int k = 0; k < nsp_g; ++k) {
            double linv = 0;
            for (int l = 0; l < nsp_g; ++l) {
                const SpeciesParameters pk = pairParameters(gas.sp[k], gas.sp[l]);
                linv += M_PI * pk.d_ref * pk.d_ref * nrho[l] *
                        pow(pk.t_ref / T, pk.omega - 0.5) *
                        sqrt(1.0 + gas.sp[k].mass / gas.sp[l].mass);
            }
            if (linv > 0) lam += y[k] / linv;
        }
        s.lambda = lam;
    }
    out[c] = s;
}

__global__ void k_pp_gather(const Index* idx, Index n,
                            const pp::GasCellMoments* cs, pp::GasCellMoments* out) {
    const Index j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = cs[idx[j]];
}

/// Mean-field feedback of the interphase ledger onto the gas, one thread
/// per deposit (host merges deposits per cell so each cell is updated
/// once).  Eq.(14) bulk shift + Eq.(15) energy ledger: the bulk work
/// de_bulk minus the energy handed to the solid (dke+dint) is split into
/// thermal/rotational parts by the equipartition fractions and absorbed
/// by rescaling peculiar velocities (Eq.18/19, degenerate-cell fallback
/// scales about the origin) and erot (Eq.21).
__global__ void k_pp_feedback(SimulationParticle* p, const Index* cell_off,
                              const pp::GasCellMoments* cs,
                              const pp::InterphaseDeposit* dep, Index ndep,
                              double fnum_s, double dt_eff) {
    const Index j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ndep) return;
    const pp::InterphaseDeposit d = dep[j];
    const int c = d.cell;
    const pp::GasCellMoments gs = cs[c];
    if (gs.real_mass <= 0) return;

    const double dp[3] = {fnum_s * d.f[0] * dt_eff,
                          fnum_s * d.f[1] * dt_eff,
                          fnum_s * d.f[2] * dt_eff};
    const double du[3] = {dp[0]/gs.real_mass, dp[1]/gs.real_mass,
                          dp[2]/gs.real_mass};
    const double de_bulk =
        -(gs.u[0]*dp[0] + gs.u[1]*dp[1] + gs.u[2]*dp[2])
        - 0.5 * gs.real_mass * (du[0]*du[0] + du[1]*du[1] + du[2]*du[2]);
    const double dke = fnum_s * d.dke, dint = fnum_s * d.dint;
    const double de_th_raw = (de_bulk - (dke + dint)) * gs.frac_th;
    const double de_rot    = (de_bulk - (dke + dint)) * gs.frac_rot;

    double phi = 1.0;
    bool scale_from_zero = false;
    if (gs.etr > 0 && fabs(de_th_raw) <= 1e-4 * gs.etr) {
        double de_th = de_th_raw;
        if (gs.etr + de_th < 1e-12 * gs.etr)
            de_th = -0.999999999 * gs.etr;
        phi = sqrt((gs.etr + de_th) / gs.etr);
    } else if (dke + dint != 0) {
        const double ke_cell =
            0.5 * gs.real_mass * (gs.u[0]*gs.u[0] + gs.u[1]*gs.u[1] +
                                  gs.u[2]*gs.u[2]) + gs.etr;
        if (ke_cell + de_th_raw > 0 && ke_cell > 0) {
            phi = sqrt((ke_cell + de_th_raw) / ke_cell);
            scale_from_zero = true;
        }
    }
    double rotfac = 1.0;
    if (gs.erot > 0 && de_rot != 0)
        rotfac = (gs.erot + de_rot) / gs.erot;

    for (Index i = cell_off[c]; i < cell_off[c + 1]; ++i) {
        SimulationParticle& q = p[i];
        if (scale_from_zero) {
            q.v[0] = static_cast<VReal>(phi * (q.v[0] + du[0]));
            q.v[1] = static_cast<VReal>(phi * (q.v[1] + du[1]));
            q.v[2] = static_cast<VReal>(phi * (q.v[2] + du[2]));
        } else {
            q.v[0] = static_cast<VReal>(phi * (q.v[0] - gs.u[0]) +
                                        gs.u[0] + du[0]);
            q.v[1] = static_cast<VReal>(phi * (q.v[1] - gs.u[1]) +
                                        gs.u[1] + du[1]);
            q.v[2] = static_cast<VReal>(phi * (q.v[2] - gs.u[2]) +
                                        gs.u[2] + du[2]);
        }
        if (rotfac != 1.0)
            q.e_rot = static_cast<VReal>(q.e_rot * rotfac);
    }
}

/// Device-side EMA fold of `cs` into `ema` (when `seed=true`, initialises `ema = cs`).
__global__ void k_pp_ema(const pp::GasCellMoments* cs, pp::GasCellMoments* ema,
                         Index n_cells, double alpha, bool seed) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    const pp::GasCellMoments s = cs[c];
    if (seed) { ema[c] = s; return; }
    pp::GasCellMoments a = ema[c];
    if (a.n <= 0 && s.n > 0) { ema[c] = s; return; }
    a.n = s.n;
    for (int d = 0; d < 3; ++d) a.u[d] += alpha * (s.u[d] - a.u[d]);
    a.temp      += alpha * (s.temp      - a.temp);
    a.rho       += alpha * (s.rho       - a.rho);
    a.mmean     += alpha * (s.mmean     - a.mmean);
    a.mu        += alpha * (s.mu        - a.mu);
    a.kappa     += alpha * (s.kappa     - a.kappa);
    a.lambda    += alpha * (s.lambda    - a.lambda);
    a.rsp       += alpha * (s.rsp       - a.rsp);
    a.cpmix     += alpha * (s.cpmix     - a.cpmix);
    a.gamma_mix += alpha * (s.gamma_mix - a.gamma_mix);
    a.wmix      += alpha * (s.wmix      - a.wmix);
    a.prandtl   += alpha * (s.prandtl   - a.prandtl);
    for (int k = 0; k < 8; ++k)
        a.nrho[k] += alpha * (s.nrho[k] - a.nrho[k]);
    ema[c] = a;
}

__device__ double dev_tbl_at(const double* x, const double* y, int n,
                             double s) {
    if (n <= 0 || !x || !y) return 0.0;
    if (s <= x[0])     return y[0];
    if (s >= x[n - 1]) return y[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const int m = (lo + hi) / 2;
        if (x[m] <= s) lo = m; else hi = m;
    }
    return y[lo] + (y[hi] - y[lo]) * (s - x[lo]) / (x[hi] - x[lo]);
}

__device__ double dev_singh_cd(const pp::GasCellMoments& gs, double vr,
                               double dp, double tp, double sigma) {
    const double T = gs.temp, gamma = gs.gamma_mix, w = gs.wmix;
    if (vr <= 0 || gs.mu <= 0 || T <= 0 || gamma <= 1) return 0;
    const double mach = vr / sqrt(gamma * gs.rsp * T);
    const double re   = gs.rho * vr * dp / gs.mu;
    if (mach <= 0 || re <= 0) return 0;
    const double knd = gs.lambda > 0 ? gs.lambda / dp : 1e30;
    const double s = mach * sqrt(0.5 * gamma), s2 = s * s;
    const double cdfm =
        (2*s2 + 1) * exp(-s2) / (sqrt(M_PI) * s2 * s)
        + (4*s2*s2 + 4*s2 - 1) * erf(s) / (2 * s2 * s2)
        + (2 * sigma / (3 * s)) * sqrt(M_PI * tp / T);
    const double gexp = gamma / (gamma - 1);
    const double wexp = (gamma + 1 - 2*w*(gamma - 1)) / (2 * gamma);
    const double wrt_base = pow(mach, 2*w) / re;
    const double fknden = 1 + knd*(2.514 + 0.8*exp(-0.55/knd));
    double ccd, wrt;
    if (mach <= 1) {
        const double th = pow(1 + 0.5*(gamma - 1)*mach*mach, gexp);
        const double ree = re * pow(th, wexp);
        const double bl = 1 + 9.4 / sqrt(ree);
        ccd = 0.272 * th * bl * bl;
        wrt = wrt_base * pow(1 + tp/T, w);
    } else {
        const double ma2 = mach*mach;
        const double mpk2 = ((gamma - 1)*ma2 + 2) /
                            (2*gamma*ma2 - (gamma - 1));
        const double tpk = T * (((gamma - 1)*ma2 + 2) *
                                (2*gamma*ma2 - (gamma - 1))) /
                           ((gamma + 1)*(gamma + 1)*ma2);
        const double upk = (2 + (gamma - 1)*ma2) / ((gamma + 1)*ma2);
        const double thpk = pow(1 + 0.5*(gamma - 1)*mpk2, gexp);
        const double beta = 1 / (0.356*mach + 0.644);
        const double reepk = re * pow(T/(beta*beta*tpk), w) *
                             pow(thpk, wexp);
        const double bl = 1 + 9.4 / sqrt(reepk);
        const double c1 =
            (0.9 - 0.272*pow(1 + (gamma - 1)*(gamma - 1) /
                                 (4*gamma), gexp)) /
            (1 - (gamma - 1) / ((gamma + 1)*0.356*mach));
        ccd = c1*(1 - beta*upk) + 0.272*thpk*bl*bl;
        wrt = wrt_base * pow(1 + tp/tpk, w);
    }
    const double br = wrt * (1 + pow(mach, 1 - 2*w));
    const double fkn = 1 / (fknden * (1 + 1.27*wrt));
    const double br18 = pow(br, 1.8);
    return ccd*fkn/(1 + br18) + cdfm*br18/(1 + br18);
}

__device__ double dev_gss_heat_rate(const pp::GasCellMoments& gs,
                                    const GasMixture& gas,
                                    double vr, double dp, double tp,
                                    double sigma) {
    const double T = gs.temp;
    if (T <= 0.0 || gs.kappa <= 0.0 || gs.mu <= 0.0) return 0.0;
    const double gamma = gs.gamma_mix;
    const double mach = (gamma > 1.0)
        ? vr / sqrt(gamma * gs.rsp * T) : 0.0;
    const double tr = T * (1.0 + sqrt(gs.prandtl) * 0.5 *
                                 (gamma - 1.0) * mach * mach);
    double nu = 2.0;
    if (vr > 0.0) {
        const double re = gs.rho * vr * dp / gs.mu;
        const double pr13 = pow(gs.prandtl, 1.0 / 3.0);
        nu = 2.0 * (1.0 + 0.17 * pow(re, 0.2) * pr13) +
             0.24 * pow(re, 0.7) * pr13;
    }
    const double qcm = M_PI * dp * gs.kappa * (tr - tp) * nu;
    const double ap  = 0.25 * M_PI * dp * dp;
    const double ttr = tp / T;
    const double lim = 2.0 / sqrt(M_PI);
    double qfm = 0.0;
    for (int k = 0; k < gas.n; ++k) {
        const double nkk = gs.nrho[k];
        if (nkk <= 0.0) continue;
        const double mk   = gas.sp[k].mass;
        const double c0sq = 2.0 * kBoltzmann * T / mk;
        const double sk   = vr / sqrt(c0sq);
        const double sk2  = sk * sk;
        double k1, k2;
        if (sk > 1.0e-8) {
            const double erfs = erf(sk);
            const double serf = 2.0 * sk / sqrt(M_PI) * exp(-sk2);
            k1 = ((3.0 + 12.0*sk2 + 4.0*sk2*sk2)*erfs +
                  (5.0 + 2.0*sk2)*serf) / (8.0 * sk);
            k2 = ((4.0 + 8.0*sk2)*erfs + 4.0*serf) / (8.0 * sk);
        } else {
            k1 = k2 = lim;
        }
        const double lamk = gas.sp[k].zeta_rot;
        qfm += sigma * mk * nkk * pow(c0sq, 1.5) * ap *
               (k1 - ttr*k2 + 0.25*lamk*(1.0 - ttr)*k2);
    }
    if (qfm * qcm <= 0.0) return 0.0;
    return qfm * qcm / (qfm + qcm);
}

/// Device-side point-particle integration + atomic per-cell feedback
/// accumulation (one thread per point particle;mirrors pp::Sys::couple).
__global__ void k_pp_integrate(pp::PointParticle* pts, Index n_pp,
                               const pp::GasCellMoments* force_cs,
                               CartesianBlock g, std::array<BoundaryKind,6> bc,
                               GasMixture gas, pp::PointParticleDeviceParameters prm,
                               double* cell_buf, double* diag_acc) {
    const SurfTable& surf = g_surf;
    const Index idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pp) return;
    pp::PointParticle p = pts[idx];
    if (!p.active) return;

    const int dep_cell = p.icell;
    double a[3] = {prm.gravity[0], prm.gravity[1], prm.gravity[2]};
    double fgas[3] = {0.0, 0.0, 0.0};
    double dvg[3]  = {0.0, 0.0, 0.0};
    double qconv_rate = 0.0;

    if (dep_cell >= 0 && dep_cell < g.n_cells) {
        const pp::GasCellMoments gs = force_cs[dep_cell];
        if (gs.n > 0 && gs.rho > 0.0 && gs.mmean > 0.0) {
            const double vr[3] = {p.v[0] - gs.u[0],
                                  p.v[1] - gs.u[1],
                                  p.v[2] - gs.u[2]};
            const double vr2  = vr[0]*vr[0] + vr[1]*vr[1] + vr[2]*vr[2];
            const double vmag = sqrt(vr2);
            const double vth  = sqrt(2.0 * kBoltzmann * gs.temp /
                                     gs.mmean + 1e-30);
            const double sr = vmag / vth;
            const double dp = 2.0 * p.radius;
            const double ap = M_PI * p.radius * p.radius;
            const double cd = (prm.drag == 1)
                ? dev_singh_cd(gs, vmag, dp, p.temp, prm.sigma)
                : dev_tbl_at(prm.drag_x, prm.drag_y, prm.n_drag_tbl, sr);
            const double fd = 0.5 * gs.rho * vr2 * ap * cd;
            if (vmag > 0.0 && fd > 0.0) {
                for (int d = 0; d < 3; ++d) {
                    fgas[d] = fd * vr[d] / vmag;
                    a[d]   -= fgas[d] / p.mass;
                    dvg[d]  = -fgas[d] / p.mass;
                }
            }
            if (prm.temperature) {
                if (prm.heat == 1) {
                    qconv_rate = dev_gss_heat_rate(gs, gas, vmag, dp,
                                                   p.temp, prm.sigma);
                } else {
                    const double st = dev_tbl_at(prm.heat_x, prm.heat_y,
                                                 prm.n_heat_tbl, sr);
                    const double taw = gs.temp +
                        0.5 * vr2 / (gs.cpmix + 1e-30);
                    qconv_rate = gs.rho * vmag * gs.cpmix *
                                 (taw - p.temp) * ap * st;
                }
            }
        }
    }
    if (prm.dem) {
        for (int d = 0; d < 3; ++d) a[d] += p.demf[d] / p.mass;
    }
    double alpha[3] = {0.0, 0.0, 0.0};
    if (prm.dem && p.moment > 0.0) {
        for (int d = 0; d < 3; ++d) alpha[d] = p.demtorque[d] / p.moment;
    }

    auto level_dev = [](const ImmersedBody& b, const double x[3]) -> float {
        const float xf[3] = {static_cast<float>(x[0]),
                             static_cast<float>(x[1]),
                             static_cast<float>(x[2])};
        return surf::level_set(b, xf);
    };
    auto normal_dev = [&](const ImmersedBody& b, const double x[3],
                          double n[3]) {
        const double h = 1e-7;
        double m = 0.0;
        for (int d = 0; d < 3; ++d) {
            double xp[3] = {x[0], x[1], x[2]};
            double xm[3] = {x[0], x[1], x[2]};
            xp[d] += h; xm[d] -= h;
            n[d] = (level_dev(b, xp) - level_dev(b, xm)) / (2.0 * h);
            m += n[d] * n[d];
        }
        m = sqrt(m);
        if (m > 0.0) for (int d = 0; d < 3; ++d) n[d] /= m;
        else { n[0] = 1.0; n[1] = n[2] = 0.0; }
    };

    const double tiny = 1e-14;
    double trem = prm.dt_eff, used = 0.0;
    const double v0[3] = {p.v[0], p.v[1], p.v[2]};
    int nbounce = 0;
    while (trem > tiny && p.active) {
        double thit = trem + 1.0; int hface = -1;
        for (int d = 0; d < 3; ++d) {
            const bool per = (bc[2*d] == BoundaryKind::Periodic &&
                              bc[2*d+1] == BoundaryKind::Periodic);
            if (per) continue;
            for (int side = 0; side < 2; ++side) {
                const int face = 2*d + side;
                const bool outflow = (bc[face] == BoundaryKind::Outlet ||
                                      bc[face] == BoundaryKind::Inlet);
                if (!outflow && (prm.dem || !is_wall(bc[face])))
                    continue;
                const double tgt = side ? g.ghi[d] : g.glo[d];
                double tc = -1.0;
                if (fabs(a[d]) < 1e-20) {
                    if (fabs(p.v[d]) > 1e-20)
                        tc = (tgt - p.x[d]) / p.v[d];
                } else {
                    const double qa = 0.5*a[d], qb = p.v[d],
                                 qc = p.x[d] - tgt;
                    const double disc = qb*qb - 4*qa*qc;
                    if (disc >= 0.0) {
                        const double sq = sqrt(disc);
                        const double t1 = (-qb - sq)/(2*qa),
                                     t2 = (-qb + sq)/(2*qa);
                        if (t1 > tiny) tc = t1;
                        if (t2 > tiny && (tc < 0.0 || t2 < tc)) tc = t2;
                    }
                }
                if (tc > tiny && tc <= trem + tiny && tc < thit) {
                    thit = tc; hface = face;
                }
            }
        }
        double tseg = thit < trem ? thit : trem;
        double xs[3] = {p.x[0] + p.v[0]*tseg + 0.5*a[0]*tseg*tseg,
                        p.x[1] + p.v[1]*tseg + 0.5*a[1]*tseg*tseg,
                        p.x[2] + p.v[2]*tseg + 0.5*a[2]*tseg*tseg};
        int    bhit = -1; double tbhit = 0.0;
        if (prm.surf && surf.n > 0) {
            for (std::uint8_t b = 0; b < surf.n; ++b) {
                const auto& bd = surf.body[b];
                if (level_dev(bd, p.x) < 0.f) continue;
                if (level_dev(bd, xs) >= 0.f) continue;
                double lo = 0.0, hi = tseg;
                for (int it = 0; it < 40; ++it) {
                    const double mid = 0.5*(lo + hi);
                    const double xm[3] = {
                        p.x[0] + p.v[0]*mid + 0.5*a[0]*mid*mid,
                        p.x[1] + p.v[1]*mid + 0.5*a[1]*mid*mid,
                        p.x[2] + p.v[2]*mid + 0.5*a[2]*mid*mid};
                    if (level_dev(bd, xm) < 0.f) hi = mid;
                    else                         lo = mid;
                }
                const double t = 0.5*(lo + hi);
                const double xh[3] = {
                    p.x[0] + p.v[0]*t + 0.5*a[0]*t*t,
                    p.x[1] + p.v[1]*t + 0.5*a[1]*t*t,
                    p.x[2] + p.v[2]*t + 0.5*a[2]*t*t};
                double nrm[3]; normal_dev(bd, xh, nrm);
                const double vn =
                    (p.v[0] + a[0]*t)*nrm[0] +
                    (p.v[1] + a[1]*t)*nrm[1] +
                    (p.v[2] + a[2]*t)*nrm[2];
                if (vn < 0.0 && (bhit < 0 || t < tbhit)) {
                    bhit = b; tbhit = t;
                }
            }
        }

        const double dt2 = (bhit >= 0) ? tbhit
                           : (hface >= 0 ? thit : trem);
        for (int d = 0; d < 3; ++d) {
            p.x[d]     += p.v[d]*dt2 + 0.5*a[d]*dt2*dt2;
            p.v[d]     += a[d]*dt2;
            p.omega[d] += alpha[d]*dt2;
        }
        if (prm.temperature && p.mass > 0.0 && p.cp > 0.0)
            p.temp += dt2 * qconv_rate / (p.mass * p.cp);
        trem -= dt2; used += dt2;

        if (bhit >= 0) {
            double nrm[3]; normal_dev(surf.body[bhit], p.x, nrm);
            const double vn = p.v[0]*nrm[0] + p.v[1]*nrm[1] + p.v[2]*nrm[2];
            if (vn < 0.0) {
                const double j = (1.0 + prm.surf_e) * vn;
                for (int d = 0; d < 3; ++d) p.v[d] -= j*nrm[d];
            }
            for (int d = 0; d < 3; ++d) p.x[d] += nrm[d] * 1e-9;
            if (++nbounce > 32) break;
            continue;
        }
        if (hface >= 0) {
            if (bc[hface] == BoundaryKind::Outlet || bc[hface] == BoundaryKind::Inlet) {
                p.active = 0; break;
            }
            const int d = hface / 2, side = hface & 1;
            p.x[d] = side ? g.ghi[d] - 1e-12 : g.glo[d] + 1e-12;
            if (p.v[d] * (side ? 1 : -1) > 0.0) p.v[d] = 0.0;
            continue;
        }
        break;
    }

    if (used > 0.0 && dep_cell >= 0 && dep_cell < g.n_cells) {
        const double dv[3] = {dvg[0]*used, dvg[1]*used, dvg[2]*used};
        const double dke =
            p.mass * (v0[0]*dv[0] + v0[1]*dv[1] + v0[2]*dv[2]) +
            0.5 * p.mass * (dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2]);
        const double dint = prm.temperature ? qconv_rate * used : 0.0;
        const double frac = used / prm.dt_eff;
        double* cb = cell_buf + 5 * dep_cell;
        for (int k = 0; k < 3; ++k) {
            if (fgas[k] != 0.0) {
                atomicAdd(&cb[k], fgas[k] * frac);
                if (diag_acc)
                    atomicAdd(&diag_acc[k], -prm.fnum_s * fgas[k] * used);
            }
        }
        if (dke != 0.0)  atomicAdd(&cb[3], dke);
        if (dint != 0.0) {
            atomicAdd(&cb[4], dint);
            if (diag_acc) atomicAdd(&diag_acc[3], prm.fnum_s * dint);
        }
    }

    if (p.active) {
        for (int d = 0; d < 3; ++d) {
            const bool per = (bc[2*d] == BoundaryKind::Periodic &&
                              bc[2*d+1] == BoundaryKind::Periodic);
            if (!per) {
                if (is_wall(bc[2*d]) && p.x[d] < g.glo[d]) {
                    p.x[d] = g.glo[d] + 1e-12;
                    if (p.v[d] < 0.0) p.v[d] = 0.0;
                }
                if (is_wall(bc[2*d+1]) && p.x[d] > g.ghi[d]) {
                    p.x[d] = g.ghi[d] - 1e-12;
                    if (p.v[d] > 0.0) p.v[d] = 0.0;
                }
                if (p.x[d] < g.glo[d] || p.x[d] >= g.ghi[d]) {
                    p.active = 0; break;
                }
            } else {
                const double L = g.ghi[d] - g.glo[d];
                p.x[d] -= floor((p.x[d] - g.glo[d]) / L) * L;
            }
        }
        if (p.active) {
            Index lc[3];
            for (int d = 0; d < 3; ++d) {
                Index gi = static_cast<Index>(
                    floor((p.x[d] - g.glo[d]) / g.dx[d]));
                if (gi < 0) gi = 0;
                if (gi >= g.n_global[d]) gi = g.n_global[d] - 1;
                lc[d] = gi - g.i0[d];
            }
            p.icell = static_cast<int>(
                lc[0] + g.n_local[0] * (lc[1] + g.n_local[1] * lc[2]));
        }
    }
    pts[idx] = p;
}

/// Apply the per-cell feedback ledger `cell_buf[5*c]` directly onto the
/// sorted DSMC particles (one thread per cell; empty cells exit immediately).
__global__ void k_pp_feedback_cell(SimulationParticle* p, const Index* cell_off,
                                   const pp::GasCellMoments* cs,
                                   const double* cell_buf, Index n_cells,
                                   double fnum_s, double dt_eff) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells || fnum_s <= 0.0) return;
    const double* cb = cell_buf + 5 * c;
    const double fx = cb[0], fy = cb[1], fz = cb[2],
                 dke_raw = cb[3], dint_raw = cb[4];
    if (fx == 0.0 && fy == 0.0 && fz == 0.0 &&
        dke_raw == 0.0 && dint_raw == 0.0)
        return;

    const pp::GasCellMoments gs = cs[c];
    if (gs.real_mass <= 0.0) return;

    const double dp[3] = {fnum_s * fx * dt_eff,
                          fnum_s * fy * dt_eff,
                          fnum_s * fz * dt_eff};
    const double du[3] = {dp[0]/gs.real_mass, dp[1]/gs.real_mass,
                          dp[2]/gs.real_mass};
    const double de_bulk =
        -(gs.u[0]*dp[0] + gs.u[1]*dp[1] + gs.u[2]*dp[2])
        - 0.5 * gs.real_mass * (du[0]*du[0] + du[1]*du[1] + du[2]*du[2]);
    const double dke = fnum_s * dke_raw, dint = fnum_s * dint_raw;
    const double de_th_raw = (de_bulk - (dke + dint)) * gs.frac_th;
    const double de_rot    = (de_bulk - (dke + dint)) * gs.frac_rot;

    double phi = 1.0;
    bool scale_from_zero = false;
    if (gs.etr > 0.0 && fabs(de_th_raw) <= 1e-4 * gs.etr) {
        double de_th = de_th_raw;
        if (gs.etr + de_th < 1e-12 * gs.etr)
            de_th = -0.999999999 * gs.etr;
        phi = sqrt((gs.etr + de_th) / gs.etr);
    } else if (dke + dint != 0.0) {
        const double ke_cell =
            0.5 * gs.real_mass * (gs.u[0]*gs.u[0] + gs.u[1]*gs.u[1] +
                                  gs.u[2]*gs.u[2]) + gs.etr;
        if (ke_cell + de_th_raw > 0.0 && ke_cell > 0.0) {
            phi = sqrt((ke_cell + de_th_raw) / ke_cell);
            scale_from_zero = true;
        }
    }
    double rotfac = 1.0;
    if (gs.erot > 0.0 && de_rot != 0.0)
        rotfac = (gs.erot + de_rot) / gs.erot;

    for (Index i = cell_off[c]; i < cell_off[c + 1]; ++i) {
        SimulationParticle& q = p[i];
        if (scale_from_zero) {
            q.v[0] = static_cast<VReal>(phi * (q.v[0] + du[0]));
            q.v[1] = static_cast<VReal>(phi * (q.v[1] + du[1]));
            q.v[2] = static_cast<VReal>(phi * (q.v[2] + du[2]));
        } else {
            q.v[0] = static_cast<VReal>(phi * (q.v[0] - gs.u[0]) +
                                        gs.u[0] + du[0]);
            q.v[1] = static_cast<VReal>(phi * (q.v[1] - gs.u[1]) +
                                        gs.u[1] + du[1]);
            q.v[2] = static_cast<VReal>(phi * (q.v[2] - gs.u[2]) +
                                        gs.u[2] + du[2]);
        }
        if (rotfac != 1.0)
            q.e_rot = static_cast<VReal>(q.e_rot * rotfac);
    }
}

// ----------------------------------------------------------- thermostat ---

/// Isothermal bath pass 1: one thread per cell.  First pass computes the
/// mass-weighted bulk velocity u (stored to th_u for the apply kernel),
/// second accumulates the peculiar kinetic energy.  The per-cell sum is
/// weighted by n/(n-1) — the bulk velocity is estimated from the same n
/// particles, so the raw sum is biased low by (n-1)/n (sample-variance /
/// Bessel correction); cells with n < 2 carry no measurable peculiar
/// energy and are skipped.  acc = {N, S_corr, E_rot, Z_rot, S_raw}:
/// S_corr feeds the T estimate, S_raw is the unccorrected sum used for
/// the removed-heat bookkeeping — the real peculiar KE is S_raw/2, and
/// neither the 1/2 nor the Bessel factor can be recovered downstream.
/// atomicAdd per cell: a handful of doubles, no contention concern.
__global__ void k_th_state(const SimulationParticle* p, const Index* cell_off,
                           Index n_cells, GasMixture gas,
                           double* th_u, double* acc) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    const Index beg = cell_off[c], end = cell_off[c + 1];
    double sm = 0, mv[3] = {0, 0, 0};
    Index cnt = 0;
    for (Index i = beg; i < end; ++i) {
        const SimulationParticle& q = p[i];
        const double m = gas.sp[q.species].mass;
        sm += m;
        mv[0] += m * q.v[0]; mv[1] += m * q.v[1]; mv[2] += m * q.v[2];
        ++cnt;
    }
    if (cnt == 0 || sm <= 0) {
        th_u[3*c] = th_u[3*c+1] = th_u[3*c+2] = 0;
        return;
    }
    const double u[3] = {mv[0]/sm, mv[1]/sm, mv[2]/sm};
    th_u[3*c] = u[0]; th_u[3*c+1] = u[1]; th_u[3*c+2] = u[2];
    double et2 = 0, ser = 0, szr = 0;
    for (Index i = beg; i < end; ++i) {
        const SimulationParticle& q = p[i];
        const double m = gas.sp[q.species].mass;
        const double dx = q.v[0] - u[0], dy = q.v[1] - u[1],
                     dz = q.v[2] - u[2];
        et2 += m * (dx*dx + dy*dy + dz*dz);
        ser += q.e_rot;
        szr += gas.sp[q.species].zeta_rot;
    }
    atomicAdd(acc + 0, static_cast<double>(cnt));
    if (cnt >= 2)
        atomicAdd(acc + 1, et2 * cnt / static_cast<double>(cnt - 1));
    atomicAdd(acc + 2, ser);
    atomicAdd(acc + 3, szr);
    atomicAdd(acc + 4, et2);
}

/// Pass 2: one thread per sorted particle.  v' = u + lam*(v - u) scales
/// only the peculiar component — the cell's momentum and bulk kinetic
/// energy are invariant by construction.  e_rot/e_vib are energies, so
/// they take the linear factor r_int (T0/T_rot), not lam^2.
__global__ void k_th_apply(SimulationParticle* p, Index n, const Index* cell_s,
                           const double* th_u, double lam, double r_int) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || p[i].flag) return;
    const double* u = th_u + 3 * cell_s[i];
    for (int d = 0; d < 3; ++d)
        p[i].v[d] = static_cast<VReal>(u[d] + lam * (p[i].v[d] - u[d]));
    if (r_int != 1.0) {
        p[i].e_rot = static_cast<VReal>(p[i].e_rot * r_int);
        p[i].e_vib = static_cast<VReal>(p[i].e_vib * r_int);
    }
}

// -------------------------------------------------------------- forcing ---

/// Physical-space mode-sum forcing: per particle, evaluate
///   F(x) = sum_i  e_i cos(k_i . x + phi_i)
/// accumulate {M, Q, R} = {sum m, sum m v.F, sum m F^2} with the
/// pre-kick velocity, then v += Adt*F.  The mode field is analytic in
/// x, so this kernel does not need the sorted order or cell offsets.
/// Block-tree reduction keeps the three global atomicAdds to one per
/// block (a per-particle atomic on 3 doubles would serialize the whole
/// device at 1e8 particles).
__global__ void k_force_kick(SimulationParticle* p, Index n, const fc::Mode* modes,
                             int nmodes, float Adt, GasMixture gas,
                             double* acc) {
    __shared__ double sm[256], sq[256], sr[256];
    const int t = threadIdx.x;
    const Index i = blockIdx.x * blockDim.x + t;
    double am = 0, aq = 0, ar = 0;
    if (i < n && !p[i].flag) {
        SimulationParticle& q = p[i];
        const float x = q.x[0], y = q.x[1], z = q.x[2];
        float fx = 0.f, fy = 0.f, fz = 0.f;
        for (int m2 = 0; m2 < nmodes; ++m2) {
            const fc::Mode md = modes[m2];
            const float c = cosf(md.k[0] * x + md.k[1] * y +
                                 md.k[2] * z + md.phi);
            fx += md.e[0] * c; fy += md.e[1] * c; fz += md.e[2] * c;
        }
        const double mm = gas.sp[q.species].mass;
        am = mm;
        aq = mm * (static_cast<double>(q.v[0]) * fx +
                   static_cast<double>(q.v[1]) * fy +
                   static_cast<double>(q.v[2]) * fz);
        ar = mm * (static_cast<double>(fx) * fx +
                   static_cast<double>(fy) * fy +
                   static_cast<double>(fz) * fz);
        if (Adt != 0.f) {
            q.v[0] = static_cast<VReal>(q.v[0] + Adt * fx);
            q.v[1] = static_cast<VReal>(q.v[1] + Adt * fy);
            q.v[2] = static_cast<VReal>(q.v[2] + Adt * fz);
        }
    }
    sm[t] = am; sq[t] = aq; sr[t] = ar;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (t < w) {
            sm[t] += sm[t + w]; sq[t] += sq[t + w]; sr[t] += sr[t + w];
        }
        __syncthreads();
    }
    if (t == 0) {
        atomicAdd(acc + 0, sm[0]);
        atomicAdd(acc + 1, sq[0]);
        atomicAdd(acc + 2, sr[0]);
    }
}

/// Uniform constant body-force kick (pressure-gradient channel drive):
/// v += g*dt_eff.  No energetics controller — the momentum input is
/// meant to be balanced by wall friction.
__global__ void k_body_kick(SimulationParticle* p, Index n, float gx, float gy,
                            float gz, float dt_eff) {
    const Index i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !p[i].flag) {
        SimulationParticle& q = p[i];
        q.v[0] = static_cast<VReal>(q.v[0] + gx * dt_eff);
        q.v[1] = static_cast<VReal>(q.v[1] + gy * dt_eff);
        q.v[2] = static_cast<VReal>(q.v[2] + gz * dt_eff);
    }
}

// --------------------------------------------------------- diagnostics -----

/// 7-component accumulator reduced on device by cub::DeviceReduce.
struct DiagAcc { double v[7]; };
struct ToDiag {
    __device__ DiagAcc operator()(const SimulationParticle& q) const {
        DiagAcc a{};
        if (!q.flag) {
            a.v[0] = 1.0;
            a.v[1] = q.v[0]; a.v[2] = q.v[1]; a.v[3] = q.v[2];
            a.v[4] = 0.5 * static_cast<double>(q.v.normSquared());
            a.v[5] = q.e_rot; a.v[6] = q.e_vib;
        }
        return a;
    }
};
struct DiagPlus {
    __device__ DiagAcc operator()(const DiagAcc& a, const DiagAcc& b) const {
        DiagAcc r;
        for (int k = 0; k < 7; ++k) r.v[k] = a.v[k] + b.v[k];
        return r;
    }
};

// ============================================================ DeviceOps =====

template <class Coll>
void GasDynamicsGpuSolver<Coll>::init(SimulationParticle* p, Index n, Index ppc,
                           const CartesianBlock& g, const GasMixture& gas,
                           Real T0, const math::Vector<VReal,3>& vd, Real tgv_u0,
                           const SurfTable& surf,
                           std::uint64_t seed, cudaStream_t s, bool mixture) {
    upload_surf_table(surf, s);
    auto launch = [&]<bool mix>() {
        k_init<mix><<<blocks(n), 256, 0, s>>>(p, n, ppc, g, gas,
            static_cast<float>(T0), vd[0], vd[1], vd[2], static_cast<float>(tgv_u0), seed);
    };
    if (mixture) launch.template operator()<true>();
    else launch.template operator()<false>();
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::emit(SimulationParticle* p, Index tail, Index n_emit,
                           const Index* emit_cnt, const Index* emit_off,
                           const CartesianBlock& g, const BoundaryParameters& bc,
                           const GasMixture& gas, const SurfTable& surf,
                           Real dt, std::uint64_t seed, Index step,
                           cudaStream_t s, const InletVelocityCdf* inlet) {
    if (n_emit > 0) {
        upload_surf_table(surf, s);
        auto launch = [&](auto flux) {
            k_emit<<<blocks(n_emit), 256, 0, s>>>(p, tail, n_emit,
                emit_cnt, emit_off, g, bc, gas, static_cast<float>(dt), seed, step, flux);
        };
        if (inlet) launch(*inlet);
        else launch(nullptr);
    }
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::move(SimulationParticle* p, Index n, Real dt,
                           const CartesianBlock& g, const BoundaryParameters& bc,
                           const std::array<BoundaryKind,6>& kinds,
                           const GasMixture& gas, const SurfTable& surf,
                           Real fn, double* body_ft,
                           std::uint64_t seed, Index step, cudaStream_t s,
                           const cluster::ClusterSimulationState* clusters) {
    if (!n) return;
    if (!clusters || surf.n) upload_surf_table(surf, s);
    if (!clusters)
        k_move<false><<<blocks(n), 256, 0, s>>>(
            p, n, dt, g, bc, kinds, gas, fn, body_ft, seed, step, {}, 0.);
    else if (surf.n && clusters->carriers)
        k_move<true, true><<<blocks(n, 128), 128, 0, s>>>(
            p, n, dt, g, bc, kinds, gas, fn, body_ft, seed, step,
            clusters->cur, clusters->model.alpha_int);
    else if (surf.n)
        k_move<true><<<blocks(n, 128), 128, 0, s>>>(
            p, n, dt, g, bc, kinds, gas, fn, body_ft, seed, step,
            clusters->cur, clusters->model.alpha_int);
    else
        clusters->move_box(p, n, g, bc, kinds, dt, seed, step, s);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::mark_axis(SimulationParticle* p, Index n, const CartesianBlock& g,
                                int axis, Index cap, SimulationDeviceBuffers& sc,
                                cudaStream_t s) {
    cudaMemsetAsync(sc.send_cnt + 2 * axis, 0, 2 * sizeof(Index), s);
    if (!n) return;
    k_mark<<<blocks(n), 256, 0, s>>>(p, n, g, axis, cap, sc.send_idx,
                                   sc.send_cnt);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::pack_migrants(const SimulationParticle* p, const Index* idx,
                                    SimulationParticle* buf, Index n, const CartesianBlock& g,
                                    int axis, int side, cudaStream_t s) {
    if (n > 0)
        k_pack<<<blocks(n), 256, 0, s>>>(p, idx, buf, n, g, axis, side);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::append_raw(SimulationParticle* p, Index n,
                                 const SimulationParticle* rlo, Index nlo,
                                 const SimulationParticle* rhi, Index nhi,
                                 cudaStream_t s) {
    if (nlo) k_append<<<blocks(nlo), 256, 0, s>>>(p, n, rlo, nlo);
    if (nhi) k_append<<<blocks(nhi), 256, 0, s>>>(p, n + nlo, rhi, nhi);
}

template <class Coll>
Index GasDynamicsGpuSolver<Coll>::compact(const SimulationParticle* cur, SimulationParticle* alt, Index n,
                               SimulationDeviceBuffers& sc, cudaStream_t s) {
    cub::DeviceSelect::If(sc.cub_temp, sc.cub_temp_bytes,
                          cur, alt, sc.send_cnt /*d_count*/, n,
                          KeepAlive{}, s);
    Index n_new = 0;
    cudaMemcpyAsync(&n_new, sc.send_cnt, sizeof(Index),
                    cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    return n_new;
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::th_state(const SimulationParticle* p_sorted,
                               const SimulationDeviceBuffers& sc, const CartesianBlock& g,
                               const GasMixture& gas, cudaStream_t s) {
    const Index nc = sc.amr_n_leaves > 0 ? sc.amr_n_leaves : g.n_cells;
    cudaMemsetAsync(sc.th_acc, 0, 5 * sizeof(double), s);
    k_th_state<<<blocks(nc), 256, 0, s>>>(
        p_sorted, sc.cell_off, nc, gas, sc.th_u, sc.th_acc);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::th_apply(SimulationParticle* p_sorted, Index n,
                               const SimulationDeviceBuffers& sc,
                               double lam, double r_int, cudaStream_t s) {
    k_th_apply<<<blocks(n), 256, 0, s>>>(
        p_sorted, n, sc.cell_id_s, sc.th_u, lam, r_int);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::force_kick(SimulationParticle* p, Index n,
                                 const SimulationDeviceBuffers& sc,
                                 const GasMixture& gas, Index nmodes,
                                 float Adt, cudaStream_t s) {
    cudaMemsetAsync(sc.fc_acc, 0, 4 * sizeof(double), s);
    k_force_kick<<<blocks(n), 256, 0, s>>>(
        p, n, sc.fc_modes, static_cast<int>(nmodes), Adt, gas,
        sc.fc_acc);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::body_kick(SimulationParticle* p, Index n, const double g[3],
                                Real dt_eff, cudaStream_t s) {
    k_body_kick<<<blocks(n), 256, 0, s>>>(
        p, n, static_cast<float>(g[0]), static_cast<float>(g[1]),
        static_cast<float>(g[2]), static_cast<float>(dt_eff));
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::sort_by_cell(const SimulationParticle* cur, SimulationParticle* alt,
                                   Index n, const CartesianBlock& g,
                                   SimulationDeviceBuffers& sc, cudaStream_t s, bool rings, bool subcells,
                                   const Index* ring_ids, Index ring_count) {
    const Index nc = ring_ids ? ring_count : sc.amr_n_leaves > 0 ? sc.amr_n_leaves : g.n_cells;
    if (!n) {
        cudaMemsetAsync(sc.cell_cnt, 0, nc*sizeof(Index), s);
        cudaMemsetAsync(sc.cell_off, 0, (nc+1)*sizeof(Index), s);
        return;
    }
    if (ring_ids) k_ring_id<true><<<blocks(n), 256, 0, s>>>(cur, n, g, sc.cell_id, false, ring_ids);
    else if (rings) k_ring_id<false><<<blocks(n), 256, 0, s>>>(cur, n, g, sc.cell_id, subcells, nullptr);
    else k_cell_id<<<blocks(n), 256, 0, s>>>(
        cur, n, g, sc.amr_nodes, nc, sc.amr_is_2d, sc.cell_id);
    k_seq<<<blocks(n), 256, 0, s>>>(sc.perm, n);
    cub::DeviceRadixSort::SortPairs(sc.cub_temp, sc.cub_temp_bytes,
                                    sc.cell_id, sc.cell_id_s,
                                    sc.perm, sc.perm_s,
                                    n, 0, 32, s);
    k_gather<<<blocks(n), 256, 0, s>>>(cur, sc.perm_s, alt, n);
    cudaMemsetAsync(sc.cell_cnt, 0, nc * sizeof(Index), s);
    if (subcells) k_hist<true><<<blocks(n), 256, 0, s>>>(sc.cell_id_s, n, sc.cell_cnt);
    else k_hist<false><<<blocks(n), 256, 0, s>>>(sc.cell_id_s, n, sc.cell_cnt);
    cub::DeviceScan::ExclusiveSum(sc.cub_temp, sc.cub_temp_bytes,
                                  sc.cell_cnt, sc.cell_off, nc, s);
    cudaMemcpyAsync(sc.cell_off + nc, &n, sizeof(Index),
                    cudaMemcpyHostToDevice, s);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::collide(SimulationParticle* p, const SimulationDeviceBuffers& sc,
                              const CartesianBlock& g, const GasMixture& gas,
                              Real fn, Real dt, std::uint64_t seed,
                              Index step, cudaStream_t s) {
    const Index nc = sc.amr_n_leaves > 0 ? sc.amr_n_leaves : g.n_cells;
    const auto& sp = gas.sp[0];
    const float mr = static_cast<float>(sp.mass) * 0.5f;
    const float cr_typ = sqrtf(3.f * static_cast<float>(kBoltzmann) *
                             static_cast<float>(sp.t_ref) / mr);
    const float c2kT = 2.f * static_cast<float>(kBoltzmann) *
                       static_cast<float>(sp.t_ref) / mr;
    const float floor_val = static_cast<float>(sp.referenceCrossSection()) *
        powf(c2kT / (cr_typ * cr_typ), static_cast<float>(sp.omega) - 0.5f) *
        cr_typ;
    k_collide<Coll><<<blocks(nc), 256, 0, s>>>(
        p, sc.cell_off, nc, sc.accum, gas, static_cast<float>(fn),
        static_cast<float>(dt), static_cast<float>(1.0 / g.cell_vol),
        floor_val, sc.flow_frac, seed, step);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::sample(const SimulationParticle* p_sorted,
                             const SimulationDeviceBuffers& sc, Index n_cells,
                             cudaStream_t s) {
    k_sample<<<blocks(n_cells), 256, 0, s>>>(p_sorted, sc.cell_off,
                                           n_cells, sc.accum);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::macro(CellSamplingAccumulator* accum, Real* fields,
                            Index n_cells, Real fn, Real vol,
                            const GasMixture& gas, Index nsamp,
                            const float* flow_frac, cudaStream_t s) {
    k_macro<<<blocks(n_cells), 256, 0, s>>>(accum, fields, n_cells,
        static_cast<float>(fn), static_cast<float>(vol),
        static_cast<float>(gas.mass_avg),
        static_cast<float>(gas.zeta_rot_avg),
        static_cast<float>(gas.zeta_vib_avg), nsamp, flow_frac);
}

/// Cut-cell flow fraction per cell (3^3 sub-sample count outside all
/// bodies); 1.0 everywhere when the surface table is empty.
template <class Coll>
void GasDynamicsGpuSolver<Coll>::flow_frac(float* ff, const CartesianBlock& g,
                                const SurfTable& surf, cudaStream_t s) {
    upload_surf_table(surf, s);
    k_flow_frac<<<blocks(g.n_cells), 256, 0, s>>>(ff, g);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::pp_cellstate(const SimulationParticle* p_sorted,
                                   const SimulationDeviceBuffers& sc, const CartesianBlock& g,
                                   const GasMixture& gas, Real fn,
                                   cudaStream_t s) {
    k_pp_cellstate<<<blocks(g.n_cells), 256, 0, s>>>(
        p_sorted, sc.cell_off, g.n_cells, g, gas,
        static_cast<float>(fn), sc.flow_frac, sc.pp_cell);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::pp_gather(const Index* idx, Index n,
                                const pp::GasCellMoments* cs, pp::GasCellMoments* out,
                                cudaStream_t s) {
    if (!n) return;
    k_pp_gather<<<blocks(n), 256, 0, s>>>(idx, n, cs, out);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::pp_feedback(SimulationParticle* p_sorted,
                                  const SimulationDeviceBuffers& sc,
                                  const pp::InterphaseDeposit* dep, Index ndep,
                                  double fnum_s, double dt_eff,
                                  cudaStream_t s) {
    if (!ndep) return;
    k_pp_feedback<<<blocks(ndep), 256, 0, s>>>(
        p_sorted, sc.cell_off, sc.pp_cell, dep, ndep, fnum_s, dt_eff);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::pp_ema(const SimulationDeviceBuffers& sc, Index n_cells,
                             double alpha, bool seed, cudaStream_t s) {
    if (!n_cells) return;
    k_pp_ema<<<blocks(n_cells), 256, 0, s>>>(
        sc.pp_cell, sc.pp_ema, n_cells, alpha, seed);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::pp_step_device(SimulationParticle* p_sorted,
                                     const SimulationDeviceBuffers& sc,
                                     Index n_pp, const CartesianBlock& g,
                                     const std::array<BoundaryKind,6>& kinds,
                                     const GasMixture& gas,
                                     const SurfTable& surf,
                                     const pp::PointParticleDeviceParameters& prm,
                                     bool use_ema, cudaStream_t s) {
    if (!n_pp) return;
    upload_surf_table(surf, s);
    cudaMemsetAsync(sc.pp_cell_buf, 0,
                    static_cast<std::size_t>(5) * g.n_cells * sizeof(double),
                    s);
    const pp::GasCellMoments* force_cs = use_ema ? sc.pp_ema : sc.pp_cell;
    k_pp_integrate<<<blocks(n_pp), 256, 0, s>>>(
        sc.pp_pts, n_pp, force_cs, g, kinds, gas, prm,
        sc.pp_cell_buf, sc.pp_diag);
    if (prm.feedback && prm.fnum_s > 0.0) {
        k_pp_feedback_cell<<<blocks(g.n_cells), 256, 0, s>>>(
            p_sorted, sc.cell_off, sc.pp_cell, sc.pp_cell_buf,
            g.n_cells, prm.fnum_s, prm.dt_eff);
    }
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::diagnostics(const SimulationParticle* p, Index n,
                                  SimulationDeviceBuffers& sc, double* out7,
                                  cudaStream_t s) {
    auto it = cub::TransformInputIterator<DiagAcc, ToDiag,
                                          const SimulationParticle*>(p, ToDiag{});
    cub::DeviceReduce::Reduce(sc.cub_temp, sc.cub_temp_bytes,
                              it, reinterpret_cast<DiagAcc*>(sc.d_diag),
                              n, DiagPlus{}, DiagAcc{}, s);
    cudaMemcpyAsync(out7, sc.d_diag, 7 * sizeof(double),
                    cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
}

template <class Coll>
std::size_t GasDynamicsGpuSolver<Coll>::cub_temp_bytes(Index cap, Index n_cells,
                                            const SimulationDeviceBuffers& sc,
                                            cudaStream_t s) {
    std::size_t t = 0, best = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, t,
        sc.cell_id, sc.cell_id_s, sc.perm, sc.perm_s, cap, 0, 32, s);
    best = t;
    cub::DeviceSelect::If(nullptr, t,
        static_cast<const SimulationParticle*>(sc.sbuf_lo), sc.sbuf_hi,
        sc.send_cnt, cap, KeepAlive{}, s);
    if (t > best) best = t;
    cub::DeviceScan::ExclusiveSum(nullptr, t,
        sc.cell_cnt, sc.cell_off, n_cells, s);
    if (t > best) best = t;
    auto it = cub::TransformInputIterator<DiagAcc, ToDiag,
                        const SimulationParticle*>(sc.sbuf_lo, ToDiag{});
    cub::DeviceReduce::Reduce(nullptr, t, it,
        reinterpret_cast<DiagAcc*>(sc.d_diag), cap, DiagPlus{}, DiagAcc{}, s);
    if (t > best) best = t;
    return best;
}

// ====================================================== GPU-native AMR =====

namespace {

__global__ void k_amr_init(Index* nodes, Index* node_parent,
                           std::uint8_t* node_slot, OctreeLeaf* leaves,
                           CartesianBlock g) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= g.n_cells) return;
    Index cc[3]; g.cell_coords(c, cc);
    OctreeLeaf lf{};
    for (int d = 0; d < 3; ++d) {
        lf.dx[d] = static_cast<float>(g.dx[d]);
        lf.lo[d] = static_cast<float>(g.lo[d]) + cc[d] * lf.dx[d];
    }
    lf.root_cell   = c;
    lf.node_idx    = c;
    lf.parent_node = -1;
    lf.level       = 0;
    lf.child_slot  = 0;
    leaves[c]      = lf;
    nodes[c]       = ~c;
    node_parent[c] = -1;
    node_slot[c]   = 0;
}

/// Cut-cell flow fraction for adaptive leaves, multiplied by the leaf's
/// volume scale factor `2^(-D * level)` relative to a Level-0 root cell.
__global__ void k_flow_frac_amr(float* ff, const OctreeLeaf* leaves,
                                Index n_leaves, CartesianBlock g, bool is_2d) {
    const SurfTable& surf = g_surf;
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_leaves) return;
    const OctreeLeaf lf = leaves[c];
    const int shift = (is_2d ? 2 : 3) * static_cast<int>(lf.level);
    const float vscale = 1.0f / static_cast<float>(1u << shift);
    if (surf.n == 0) { ff[c] = vscale; return; }

    int inside = 0;
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) {
                const float p[3] = {
                    lf.lo[0] + (i + 0.5f) * lf.dx[0] * 0.25f,
                    lf.lo[1] + (j + 0.5f) * lf.dx[1] * 0.25f,
                    lf.lo[2] + (k + 0.5f) * lf.dx[2] * 0.25f};
                if (inside_any_body(surf, g, p)) ++inside;
            }
    ff[c] = vscale * (1.f - static_cast<float>(inside) * (1.f / 64.f));
}

/// Pass 1: evaluate static box, immersed-surface, and local-Knudsen criteria
/// for each active leaf cell on device.
__global__ void k_amr_decide(const OctreeLeaf* leaves, Index n_leaves,
                             const CellSamplingAccumulator* accum, const float* flow_frac,
                             CartesianBlock g, GasMixture gas, AdaptiveMeshParameters prm,
                             float fn, Index nsamp, std::int8_t* action) {
    const SurfTable& surf = g_surf;
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_leaves) return;
    const OctreeLeaf lf = leaves[c];
    const int cur_lvl = static_cast<int>(lf.level);
    const int ndim = prm.is_2d ? 2 : 3;
    int want_lvl = 0;

    // 1. Static refinement boxes
    const float hi[3] = {lf.lo[0] + lf.dx[0],
                         lf.lo[1] + lf.dx[1],
                         lf.lo[2] + lf.dx[2]};
    for (int b = 0; b < prm.n_boxes; ++b) {
        const RefinementRegion& bx = prm.boxes[b];
        bool ov = true;
        for (int d = 0; d < ndim; ++d) {
            if (hi[d] <= bx.lo[d] || lf.lo[d] >= bx.hi[d]) {
                ov = false; break;
            }
        }
        if (ov && bx.level > want_lvl) want_lvl = bx.level;
    }

    // 2. Immersed surface proximity band (cut cells or within surf_band * dx)
    if (prm.surf_level > want_lvl && surf.n > 0) {
        float xs[3], ys[3], zs[3];
        const int nx = image_shifts(g, 0, xs);
        const int ny = image_shifts(g, 1, ys);
        const int nz = image_shifts(g, 2, zs);
        const float xc[3] = {lf.lo[0] + 0.5f * lf.dx[0],
                             lf.lo[1] + 0.5f * lf.dx[1],
                             lf.lo[2] + 0.5f * lf.dx[2]};
        const float hcell = fminf(lf.dx[0],
                            prm.is_2d ? lf.dx[1] : fminf(lf.dx[1], lf.dx[2]));
        const float band_dist = prm.surf_band * hcell;
        bool near_surf = false;
        for (std::uint8_t b = 0; b < surf.n && !near_surf; ++b) {
            const ImmersedBody& bd = surf.body[b];
            for (int ix = 0; ix < nx && !near_surf; ++ix)
              for (int iy = 0; iy < ny && !near_surf; ++iy)
                for (int iz = 0; iz < nz && !near_surf; ++iz) {
                    const float p[3] = {xc[0]-xs[ix], xc[1]-ys[iy], xc[2]-zs[iz]};
                    if (static_cast<SurfaceShape>(bd.shape) == SurfaceShape::Stl) {
                        const float phi = surf::level_set(bd, p);
                        if (fabsf(phi) <= band_dist) near_surf = true;
                    } else {
                        const float phi = surf::level_set(bd, p);
                        // For quadric phi = (r/a)^2 - 1, approximate signed distance
                        // near the surface is (sqrt(max(phi+1,0)) - 1) * max_axis
                        const float d_approx =
                            fabsf(sqrtf(fmaxf(phi + 1.f, 0.f)) - 1.f) * bd.max_axis;
                        if (d_approx <= band_dist) near_surf = true;
                    }
                }
        }
        if (near_surf) want_lvl = max(want_lvl, prm.surf_level);
    }

    // 3. Local mean-free-path criterion (dx / lambda_mfp), applied only to
    // unobstructed / mostly-fluid cells (cut cells are governed by surf_level)
    const float vscale = prm.vol_scale(cur_lvl);
    if (nsamp > 0 && prm.kn_split > 0.f && flow_frac[c] >= 0.5f * vscale) {
        const double nb = accum[c].n / static_cast<double>(nsamp);
        const double v_eff = g.cell_vol * static_cast<double>(flow_frac[c]);
        if (nb > 0.0 && v_eff > 0.0) {
            const double dens = nb * static_cast<double>(fn) / v_eff;
            const double dref = gas.sp[0].d_ref;
            const double lam  = 1.0 / (1.41421356237 * M_PI * dref * dref * dens + 1e-30);
            const double h    = prm.is_2d ? fminf(lf.dx[0], lf.dx[1])
                                          : fminf(lf.dx[0], fminf(lf.dx[1], lf.dx[2]));
            const double r_kn = h / lam;
            const int K = prm.n_children();
            if (r_kn > static_cast<double>(prm.kn_split) &&
                nb >= static_cast<double>(prm.min_ppc * K)) {
                want_lvl = max(want_lvl, cur_lvl + 1);
            } else if (r_kn >= static_cast<double>(prm.kn_merge)) {
                want_lvl = max(want_lvl, cur_lvl);
            }
        }
    }

    if (want_lvl > static_cast<int>(prm.max_level))
        want_lvl = prm.max_level;

    std::int8_t act = 0;
    if (want_lvl > cur_lvl && cur_lvl < prm.max_level) act = 1;
    else if (want_lvl < cur_lvl && cur_lvl > 0)        act = -1;
    action[c] = act;
}

/// Pass 2: resolve sibling coarsening requests and populate per-leaf counts
/// for the CUB prefix sums (`leaf_cnt` and `node_cnt`).
/// Race-free invariant: `k_amr_decide` marks coarsen candidates with
/// `action[c] = -1` (< 0) and non-coarsening leaves with `>= 0`.  Here we
/// test `action[sib_leaf] < 0` and only ever write negative outcomes
/// (`-1` = coarsen leader, `-2` = absorbed sibling, `-3` = coarsen rejected
/// -> keep), so the sign `action < 0` is invariant across concurrent warps.
__global__ void k_amr_resolve_siblings(const OctreeLeaf* leaves, Index n_leaves,
                                       const Index* nodes, AdaptiveMeshParameters prm,
                                       std::int8_t* action,
                                       Index* leaf_cnt, Index* node_cnt) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_leaves) return;
    const OctreeLeaf lf = leaves[c];
    const int K = prm.n_children();
    const std::int8_t act = action[c];

    if (act == 1) {
        leaf_cnt[c] = K;
        node_cnt[c] = K;
        return;
    }
    if (act < 0 && lf.parent_node >= 0) {
        const Index base = lf.node_idx - static_cast<Index>(lf.child_slot);
        bool all_coarsen = true;
        for (int oct = 0; oct < K; ++oct) {
            const Index sval = nodes[base + oct];
            if (sval >= 0) { all_coarsen = false; break; }  // sibling is internal
            const Index sib_leaf = ~sval;
            if (sib_leaf < 0 || sib_leaf >= n_leaves ||
                action[sib_leaf] >= 0) {
                all_coarsen = false; break;
            }
        }
        if (all_coarsen) {
            if (lf.child_slot == 0) {
                action[c]   = -1;   // coarsen leader
                leaf_cnt[c] = 1;
                node_cnt[c] = 0;
            } else {
                action[c]   = -2;   // absorbed into sibling 0
                leaf_cnt[c] = 0;
                node_cnt[c] = 0;
            }
            return;
        }
        action[c] = -3;             // rejected -> keep (stays < 0!)
    }
    leaf_cnt[c] = 1;
    node_cnt[c] = 0;
}

/// Pass 4: rebuild `leaves_alt`, update `nodes[]` / `node_parent[]` /
/// `node_slot[]`, and carry over `CellAccum` moments into `accum_alt`.
__global__ void k_amr_rebuild(const OctreeLeaf* leaves, Index n_leaves,
                              const std::int8_t* action,
                              const Index* leaf_off, const Index* node_off,
                              Index n_nodes_old, AdaptiveMeshParameters prm,
                              Index* nodes, Index* node_parent,
                              std::uint8_t* node_slot,
                              OctreeLeaf* leaves_alt,
                              const CellSamplingAccumulator* accum, CellSamplingAccumulator* accum_alt) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_leaves) return;
    const std::int8_t act = action[c];
    if (act == -2) return;   // absorbed sibling in a coarsening group

    const OctreeLeaf lf = leaves[c];
    const Index out_leaf = leaf_off[c];
    const int K = prm.n_children();

    if (act == 0 || act == -3) {
        leaves_alt[out_leaf] = lf;
        nodes[lf.node_idx]   = ~out_leaf;
        accum_alt[out_leaf]  = accum[c];
        return;
    }

    if (act == 1) {   // split (1 -> K)
        const Index child_base = n_nodes_old + node_off[c];
        nodes[lf.node_idx] = child_base;
        const float cdx[3] = {
            0.5f * lf.dx[0],
            0.5f * lf.dx[1],
            prm.is_2d ? lf.dx[2] : 0.5f * lf.dx[2]
        };
        const double invK = 1.0 / static_cast<double>(K);
        CellSamplingAccumulator ch_acc = accum[c];
        ch_acc.n        *= invK;
        ch_acc.vsum[0]  *= invK;
        ch_acc.vsum[1]  *= invK;
        ch_acc.vsum[2]  *= invK;
        ch_acc.v2sum    *= invK;
        ch_acc.esum_rot *= invK;
        ch_acc.esum_vib *= invK;
        ch_acc.ncoll     = accum[c].ncoll / K;
        for (int oct = 0; oct < K; ++oct) {
            const Index cid   = out_leaf + oct;
            const Index cnode = child_base + oct;
            nodes[cnode]       = ~cid;
            node_parent[cnode] = lf.node_idx;
            node_slot[cnode]   = static_cast<std::uint8_t>(oct);

            OctreeLeaf ch{};
            ch.dx[0] = cdx[0]; ch.dx[1] = cdx[1]; ch.dx[2] = cdx[2];
            ch.lo[0] = lf.lo[0] + ((oct & 1) ? cdx[0] : 0.f);
            ch.lo[1] = lf.lo[1] + ((oct & 2) ? cdx[1] : 0.f);
            ch.lo[2] = lf.lo[2] + ((!prm.is_2d && (oct & 4)) ? cdx[2] : 0.f);
            ch.root_cell   = lf.root_cell;
            ch.node_idx    = cnode;
            ch.parent_node = lf.node_idx;
            ch.level       = static_cast<std::uint8_t>(lf.level + 1);
            ch.child_slot  = static_cast<std::uint8_t>(oct);
            leaves_alt[cid] = ch;
            accum_alt[cid]  = ch_acc;
        }
        return;
    }

    // act == -1: coarsen leader merges K siblings back into their parent node
    const Index pnode = lf.parent_node;
    CellSamplingAccumulator par_acc = accum[c];
    for (int oct = 1; oct < K; ++oct) {
        const Index sval = nodes[lf.node_idx + oct];
        if (sval < 0) {
            const Index sib = ~sval;
            if (sib >= 0 && sib < n_leaves) {
                const CellSamplingAccumulator& sa = accum[sib];
                par_acc.n        += sa.n;
                par_acc.vsum[0]  += sa.vsum[0];
                par_acc.vsum[1]  += sa.vsum[1];
                par_acc.vsum[2]  += sa.vsum[2];
                par_acc.v2sum    += sa.v2sum;
                par_acc.esum_rot += sa.esum_rot;
                par_acc.esum_vib += sa.esum_vib;
                par_acc.ncoll    += sa.ncoll;
                if (sa.sigcrmax > par_acc.sigcrmax)
                    par_acc.sigcrmax = sa.sigcrmax;
            }
        }
    }
    nodes[pnode] = ~out_leaf;

    OctreeLeaf par{};
    par.lo[0] = lf.lo[0]; par.lo[1] = lf.lo[1]; par.lo[2] = lf.lo[2];
    par.dx[0] = 2.f * lf.dx[0];
    par.dx[1] = 2.f * lf.dx[1];
    par.dx[2] = prm.is_2d ? lf.dx[2] : 2.f * lf.dx[2];
    par.root_cell   = lf.root_cell;
    par.node_idx    = pnode;
    par.parent_node = node_parent[pnode];
    par.level       = static_cast<std::uint8_t>(lf.level - 1);
    par.child_slot  = node_slot[pnode];
    leaves_alt[out_leaf] = par;
    accum_alt[out_leaf]  = par_acc;
}

/// Fold adaptive leaf accumulators back onto the Level-0 root cells
/// (`root_accum[0 .. n_root)`) and reset the leaf sample windows.
__global__ void k_amr_fold_to_root(CellSamplingAccumulator* leaf_accum,
                                   const OctreeLeaf* leaves,
                                   const float* leaf_ff,
                                   Index n_leaves,
                                   CellSamplingAccumulator* root_accum,
                                   float* root_ff) {
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_leaves) return;
    const Index r = leaves[c].root_cell;
    CellSamplingAccumulator& a = leaf_accum[c];
    atomicAdd(&root_ff[r], leaf_ff[c]);
    if (a.n > 0) {
        atomicAdd(&root_accum[r].n,        a.n);
        atomicAdd(&root_accum[r].vsum[0],  a.vsum[0]);
        atomicAdd(&root_accum[r].vsum[1],  a.vsum[1]);
        atomicAdd(&root_accum[r].vsum[2],  a.vsum[2]);
        atomicAdd(&root_accum[r].v2sum,    a.v2sum);
        atomicAdd(&root_accum[r].esum_rot, a.esum_rot);
        atomicAdd(&root_accum[r].esum_vib, a.esum_vib);
    }
    if (a.ncoll > 0)
        atomicAdd(reinterpret_cast<unsigned long long*>(&root_accum[r].ncoll),
                  static_cast<unsigned long long>(a.ncoll));
    a.n = 0; a.vsum[0] = a.vsum[1] = a.vsum[2] = 0;
    a.v2sum = 0; a.esum_rot = 0; a.esum_vib = 0; a.ncoll = 0;
}

} // namespace

template <class Coll>
void GasDynamicsGpuSolver<Coll>::amr_init(SimulationDeviceBuffers& sc, const CartesianBlock& g,
                               const SurfTable& surf, bool is_2d,
                               cudaStream_t s) {
    sc.amr_is_2d    = is_2d;
    sc.amr_n_leaves = g.n_cells;
    sc.amr_n_nodes  = g.n_cells;
    k_amr_init<<<blocks(g.n_cells), 256, 0, s>>>(
        sc.amr_nodes, sc.amr_node_parent, sc.amr_node_slot,
        sc.amr_leaves, g);
    upload_surf_table(surf, s);
    k_flow_frac_amr<<<blocks(sc.amr_n_leaves), 256, 0, s>>>(
        sc.flow_frac, sc.amr_leaves, sc.amr_n_leaves, g, is_2d);
}

template <class Coll>
bool GasDynamicsGpuSolver<Coll>::amr_adapt(SimulationDeviceBuffers& sc, const CartesianBlock& g,
                                const GasMixture& gas,
                                const SurfTable& surf,
                                const AdaptiveMeshParameters& prm, Real fn, Index nsamp,
                                cudaStream_t s) {
    const Index n_old = sc.amr_n_leaves;
    if (n_old <= 0 || prm.max_level <= 0) return false;
    upload_surf_table(surf, s);

    k_amr_decide<<<blocks(n_old), 256, 0, s>>>(
        sc.amr_leaves, n_old, sc.accum, sc.flow_frac,
        g, gas, prm, static_cast<float>(fn), nsamp, sc.amr_action);
    k_amr_resolve_siblings<<<blocks(n_old), 256, 0, s>>>(
        sc.amr_leaves, n_old, sc.amr_nodes, prm,
        sc.amr_action, sc.amr_leaf_cnt, sc.amr_node_cnt);

    cub::DeviceScan::ExclusiveSum(sc.cub_temp, sc.cub_temp_bytes,
                                  sc.amr_leaf_cnt, sc.amr_leaf_off, n_old, s);
    cub::DeviceScan::ExclusiveSum(sc.cub_temp, sc.cub_temp_bytes,
                                  sc.amr_node_cnt, sc.amr_node_off, n_old, s);

    Index last_lcnt = 0, last_loff = 0, last_ncnt = 0, last_noff = 0;
    cudaMemcpyAsync(&last_lcnt, sc.amr_leaf_cnt + (n_old - 1), sizeof(Index),
                    cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(&last_loff, sc.amr_leaf_off + (n_old - 1), sizeof(Index),
                    cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(&last_ncnt, sc.amr_node_cnt + (n_old - 1), sizeof(Index),
                    cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(&last_noff, sc.amr_node_off + (n_old - 1), sizeof(Index),
                    cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);

    const Index n_leaves_new = last_loff + last_lcnt;
    const Index n_nodes_add  = last_noff + last_ncnt;
    if (n_leaves_new <= 0 ||
        n_leaves_new > sc.amr_max_cells ||
        sc.amr_n_nodes + n_nodes_add > sc.amr_max_nodes) {
        return false;   // pool capacity reached -> keep current tree intact
    }
    if (n_leaves_new == n_old && n_nodes_add == 0) {
        // Check if any coarsening occurred when net count happened to stay equal
        // (n_nodes_add == 0 means zero splits, so n_leaves_new == n_old implies
        // zero coarsens as well).
        return false;
    }

    k_amr_rebuild<<<blocks(n_old), 256, 0, s>>>(
        sc.amr_leaves, n_old, sc.amr_action,
        sc.amr_leaf_off, sc.amr_node_off, sc.amr_n_nodes, prm,
        sc.amr_nodes, sc.amr_node_parent, sc.amr_node_slot,
        sc.amr_leaves_alt, sc.accum, sc.accum_alt);

    std::swap(sc.amr_leaves, sc.amr_leaves_alt);
    std::swap(sc.accum,      sc.accum_alt);
    sc.amr_n_leaves = n_leaves_new;
    sc.amr_n_nodes += n_nodes_add;

    k_flow_frac_amr<<<blocks(sc.amr_n_leaves), 256, 0, s>>>(
        sc.flow_frac, sc.amr_leaves, sc.amr_n_leaves, g, sc.amr_is_2d);
    return true;
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::amr_macro_to_root(SimulationDeviceBuffers& sc, Real* fields,
                                        const CartesianBlock& g, Real fn,
                                        const GasMixture& gas, Index nsamp,
                                        cudaStream_t s) {
    cudaMemsetAsync(sc.accum_alt, 0, g.n_cells * sizeof(CellSamplingAccumulator), s);
    // Reuse amr_leaf_cnt (cast as float*) as temporary root flow_frac sum
    float* root_ff = reinterpret_cast<float*>(sc.amr_leaf_cnt);
    cudaMemsetAsync(root_ff, 0, g.n_cells * sizeof(float), s);
    k_amr_fold_to_root<<<blocks(sc.amr_n_leaves), 256, 0, s>>>(
        sc.accum, sc.amr_leaves, sc.flow_frac, sc.amr_n_leaves,
        sc.accum_alt, root_ff);
    k_macro<<<blocks(g.n_cells), 256, 0, s>>>(
        sc.accum_alt, fields, g.n_cells,
        static_cast<float>(fn), static_cast<float>(g.cell_vol),
        static_cast<float>(gas.mass_avg),
        static_cast<float>(gas.zeta_rot_avg),
        static_cast<float>(gas.zeta_vib_avg), nsamp, root_ff);
}

template <class Coll>
void GasDynamicsGpuSolver<Coll>::axis_weights(const SimulationDeviceBuffers& sc, const CartesianBlock& g,
                                   float extra, double* wx, double* wy,
                                   double* wz, cudaStream_t s, const Index* roots, Index ring_count) {
    if (roots) {
        if (ring_count) k_axis_weights<true><<<blocks(ring_count), 256, 0, s>>>(
            sc.cell_cnt, nullptr, ring_count, false, extra, g, wx, wy, wz, roots);
        return;
    }
    const bool  amr = sc.amr_n_leaves > 0;
    const Index nc  = amr ? sc.amr_n_leaves : g.n_cells;
    k_axis_weights<false><<<blocks(nc), 256, 0, s>>>(
        sc.cell_cnt, sc.amr_leaves, nc, amr, extra, g, wx, wy, wz, nullptr);
}

// ------------------------------------------------ explicit instantiation ---
template struct GasDynamicsGpuSolver<collision::VhsMonatomic>;
template struct GasDynamicsGpuSolver<collision::VhsLb>;
template struct GasDynamicsGpuSolver<collision::VssLb>;

} // namespace dsmc
