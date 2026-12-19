// tests/test_gpu.cpp — kernel-level tests, run on one GPU (no MPI needed).
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "numerics/PrecisionTypes.hpp"
#include "kinetics/GasSpecies.hpp"
#include "kinetics/BinaryCollisions.hpp"
#include "mesh/CartesianBlock.hpp"
#include "particles/SimulationParticle.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "geometry/TriangulatedSurface.hpp"
#include "cuda/GasDynamicsKernels.cuh"

using namespace dsmc;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

using Ops = GasDynamicsGpuSolver<collision::VssLb>;

namespace {

#define CK(x) REQUIRE((x) == cudaSuccess)

/// 4x4x4 unit-cube grid, single rank covering the whole domain.
CartesianBlock unit_grid() {
    CartesianBlock g{};
    for (int d = 0; d < 3; ++d) {
        g.glo[d] = 0; g.ghi[d] = 1;
        g.lo[d]  = 0; g.hi[d]  = 1;
        g.dx[d]  = 0.25; g.inv_dx[d] = 4.0;
        g.n_local[d] = 4; g.n_global[d] = 4; g.i0[d] = 0;
    }
    g.n_cells = 64;
    g.cell_vol = 0.25 * 0.25 * 0.25;
    return g;
}

GasMixture n2_table() {
    GasMixture g{};
    g.sp[0] = preset::N2;
    g.cdf[0] = 1.0; g.n = 1;
    g.mass_avg = preset::N2.mass;
    g.zeta_rot_avg = preset::N2.zeta_rot;
    g.zeta_vib_avg = preset::N2.zeta_vib;
    return g;
}

struct DevParticles {
    SimulationParticle* p = nullptr; Index cap = 0;
    explicit DevParticles(Index c) : cap(c) {
        CK(cudaMalloc(&p, cap * sizeof(SimulationParticle)));
    }
    ~DevParticles() { cudaFree(p); }
    DevParticles(const DevParticles&) = delete;
    DevParticles& operator=(const DevParticles&) = delete;
    std::vector<SimulationParticle> get(Index n) const {
        std::vector<SimulationParticle> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(SimulationParticle),
                      cudaMemcpyDeviceToHost));
        return h;
    }
    void put(const std::vector<SimulationParticle>& h) {
        CK(cudaMemcpy(p, h.data(), h.size() * sizeof(SimulationParticle),
                      cudaMemcpyHostToDevice));
    }
};

/// Fully-allocated DeviceScratch (incl. queried cub temp) for tests.
struct DevScratch {
    SimulationDeviceBuffers sc{};
    std::vector<void*> mem;
    ~DevScratch() { for (void* p : mem) cudaFree(p); }
    DevScratch(const DevScratch&) = delete;
    DevScratch& operator=(const DevScratch&) = delete;

    template <class T> T* alloc(std::size_t n) {
        T* p = nullptr;
        CK(cudaMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)));
        mem.push_back(p);
        return p;
    }
    DevScratch(Index cap, Index n_cells) {
        sc.cell_id   = alloc<Index>(cap);
        sc.cell_id_s = alloc<Index>(cap);
        sc.perm      = alloc<Index>(cap);
        sc.perm_s    = alloc<Index>(cap);
        sc.cell_off  = alloc<Index>(n_cells + 1);
        sc.cell_cnt  = alloc<Index>(n_cells);
        sc.send_idx  = alloc<Index>(6 * cap);
        sc.send_cnt  = alloc<Index>(8);
        sc.sbuf_lo   = alloc<SimulationParticle>(cap);
        sc.sbuf_hi   = alloc<SimulationParticle>(cap);
        sc.accum     = alloc<CellSamplingAccumulator>(n_cells);
        sc.d_diag    = alloc<double>(8);
        sc.flow_frac = alloc<float>(n_cells);
        sc.pp_cell     = alloc<pp::GasCellMoments>(n_cells);
        sc.pp_ema      = alloc<pp::GasCellMoments>(n_cells);
        sc.pp_gather   = alloc<pp::GasCellMoments>(256);
        sc.pp_idx      = alloc<Index>(256);
        sc.pp_dep      = alloc<pp::InterphaseDeposit>(256);
        sc.pp_pts      = alloc<pp::PointParticle>(256);
        sc.pp_cell_buf = alloc<double>(5 * n_cells);
        sc.pp_diag     = alloc<double>(4);
        sc.th_u      = alloc<double>(3 * n_cells);
        sc.th_acc    = alloc<double>(5);
        sc.fc_modes  = alloc<fc::Mode>(512);
        sc.fc_acc    = alloc<double>(4);
        {
            std::vector<float> ones(static_cast<std::size_t>(n_cells), 1.f);
            CK(cudaMemcpy(sc.flow_frac, ones.data(),
                          n_cells * sizeof(float), cudaMemcpyHostToDevice));
        }
        CK(cudaMemset(sc.accum, 0, n_cells * sizeof(CellSamplingAccumulator)));
        sc.cub_temp_bytes = Ops::cub_temp_bytes(cap, n_cells, sc, 0);
        sc.cub_temp = alloc<std::byte>(sc.cub_temp_bytes + 256);
    }
};

BoundaryParameters bc_300() {
    BoundaryParameters b{};
    for (int f = 0; f < 6; ++f) { b.T[f] = 300.0; b.alpha[f] = 1.0; }
    return b;
}

} // namespace

TEST_CASE("init: positions inside box, Maxwellian stats", "[gpu]") {
    const auto g = unit_grid();
    const Index n = g.n_cells * 20;
    DevParticles P(n);
    math::Vector<VReal,3> drift{10.f, 0.f, 0.f};
    const auto gas = n2_table();
    Ops::init(P.p, n, 20, g, gas, 300.0, drift, 0.0, SurfTable{}, 42, 0);
    CK(cudaDeviceSynchronize());
    auto h = P.get(n);

    double sx = 0, sx2 = 0;
    for (const auto& q : h) {
        REQUIRE(q.flag == 0);
        REQUIRE(q.species == 0);
        for (int d = 0; d < 3; ++d) {
            REQUIRE(q.x[d] >= 0.f);
            REQUIRE(q.x[d] < 1.f);
        }
        REQUIRE(q.e_rot >= 0.f);
        REQUIRE(q.e_vib >= 0.f);
        sx += q.v[0]; sx2 += double(q.v[0]) * q.v[0];
    }
    const double sig2 = kBoltzmann * 300.0 / gas.sp[0].mass;
    const double mean = sx / n, var = sx2 / n - mean * mean;
    REQUIRE(std::abs(mean - 10.0) < 3.0 * std::sqrt(sig2 / n) * 3);
    REQUIRE(std::abs(var / sig2 - 1.0) < 0.10);
}

TEST_CASE("move: specular wall reflects position and velocity", "[gpu]") {
    auto g = unit_grid();
    g.phys_face[2] = 1;                                  // y- physical wall
    std::array<BoundaryKind,6> kinds{};
    kinds[2] = BoundaryKind::WallSpecular;
    auto bc = bc_300();

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.01f, 0.f};
    h[0].v = {0.f, -300.f, 0.f};
    h[0].flag = 0;
    P.put(h);

    Ops::move(P.p, 1, 1e-4, g, bc, kinds, n2_table(), SurfTable{}, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE(h[0].flag == 0);
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.02, 1e-6));       // mirrored inside
    REQUIRE_THAT(h[0].v[1], WithinAbs(300.0, 1e-4));      // normal flipped
    REQUIRE_THAT(h[0].v[0], WithinAbs(0.0, 1e-4));
}

TEST_CASE("move: outlet kills; interior stays", "[gpu]") {
    auto g = unit_grid();
    g.phys_face[1] = 1;
    std::array<BoundaryKind,6> kinds{};
    kinds[1] = BoundaryKind::Outlet;
    auto bc = bc_300();

    DevParticles P(4);
    std::vector<SimulationParticle> h(2);
    h[0].x = {0.99f, 0.5f, 0.f}; h[0].v = { 400.f, 0.f, 0.f}; h[0].flag = 0;
    h[1].x = {0.50f, 0.5f, 0.f}; h[1].v = { 100.f, 0.f, 0.f}; h[1].flag = 0;
    P.put(h);

    Ops::move(P.p, 2, 1e-3, g, bc, kinds, n2_table(), SurfTable{}, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(2);
    REQUIRE(h[0].flag == deadFlag());                    // escaped through x+
    REQUIRE(h[1].flag == 0);
    REQUIRE_THAT(h[1].x[0], WithinAbs(0.6, 1e-6));
}

TEST_CASE("mark+pack: index lists, flags, periodic wrap", "[gpu]") {
    auto g = unit_grid();
    g.wrap_face[0] = 1;                                   // x- is periodic edge
    g.wrap_face[1] = 1;

    DevParticles P(8);
    DevScratch S(8, g.n_cells);

    std::vector<SimulationParticle> h(4);
    h[0].x = {-0.10f, 0.5f, 0.f}; h[0].flag = 0;          // out lo-x
    h[1].x = { 1.05f, 0.5f, 0.f}; h[1].flag = 0;          // out hi-x
    h[2].x = { 0.50f, 0.5f, 0.f}; h[2].flag = 0;          // inside
    h[3].x = {-0.20f, 0.5f, 0.f}; h[3].flag = 0;          // out lo-x
    P.put(h);

    Ops::mark_axis(P.p, 4, g, 0, 8, S.sc, 0);
    Index cnt[2];
    CK(cudaMemcpy(cnt, S.sc.send_cnt, 2 * sizeof(Index),
                  cudaMemcpyDeviceToHost));
    REQUIRE(cnt[0] == 2);
    REQUIRE(cnt[1] == 1);

    // pack lo with wrap -> x becomes 1-0.1 = 0.9 (mod domain length)
    Ops::pack_migrants(P.p, S.sc.send_idx, S.sc.sbuf_lo, cnt[0], g, 0, 0, 0);
    CK(cudaDeviceSynchronize());
    std::vector<SimulationParticle> sb(2);
    CK(cudaMemcpy(sb.data(), S.sc.sbuf_lo, 2 * sizeof(SimulationParticle),
                  cudaMemcpyDeviceToHost));
    std::vector<float> xs{sb[0].x[0], sb[1].x[0]};
    std::sort(xs.begin(), xs.end());
    REQUIRE_THAT(xs[0], WithinAbs(0.8, 1e-5));            // -0.2 wrapped
    REQUIRE_THAT(xs[1], WithinAbs(0.9, 1e-5));            // -0.1 wrapped
    REQUIRE(sb[0].flag == 0);

    h = P.get(4);
    REQUIRE((h[0].flag & sentFlag(0,0)) != 0);
    REQUIRE(h[2].flag == 0);
}

TEST_CASE("append + compact via cub::DeviceSelect", "[gpu]") {
    DevParticles P(8), ALT(8);
    DevScratch S(8, 64);

    std::vector<SimulationParticle> h(3);
    for (int i = 0; i < 3; ++i) { h[i].x = {0.1f*i,0.f,0.f}; h[i].flag = 0; }
    h[1].flag = deadFlag();
    P.put(h);

    std::vector<SimulationParticle> add(1);
    add[0].x = {9.f,9.f,9.f}; add[0].flag = 0;
    SimulationParticle* add_d; CK(cudaMalloc(&add_d, sizeof(SimulationParticle)));
    CK(cudaMemcpy(add_d, add.data(), sizeof(SimulationParticle),
                  cudaMemcpyHostToDevice));
    Ops::append_raw(P.p, 3, add_d, 1, nullptr, 0, 0);
    CK(cudaDeviceSynchronize());
    cudaFree(add_d);

    const Index n_new = Ops::compact(P.p, ALT.p, 4, S.sc, 0);
    REQUIRE(n_new == 3);
    h = ALT.get(3);
    REQUIRE_THAT(h[2].x[0], WithinAbs(9.0, 1e-6));        // appended survives
    for (const auto& q : h) REQUIRE(q.flag == 0);
}

TEST_CASE("emit: inlet particles enter through the face", "[gpu]") {
    auto g = unit_grid();
    g.phys_face[0] = 1;
    BoundaryParameters bc{};
    bc.T[0] = 300.0; bc.vel[0] = {50.f, 0.f, 0.f}; bc.n_in[0] = 1e20;

    DevParticles P(64);
    Index cnt[6] = {64,0,0,0,0,0}, off[6] = {0,0,0,0,0,0};
    Index* dc; CK(cudaMalloc(&dc, 6 * sizeof(Index)));
    Index* df; CK(cudaMalloc(&df, 6 * sizeof(Index)));
    CK(cudaMemcpy(dc, cnt, sizeof(cnt), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(df, off, sizeof(off), cudaMemcpyHostToDevice));

    Ops::emit(P.p, 0, 64, dc, df, g, bc, n2_table(), SurfTable{},
              1e-4, 1, 0, 0);
    CK(cudaDeviceSynchronize());
    auto h = P.get(64);
    for (const auto& q : h) {
        REQUIRE(q.flag == 0);
        // phase-spread insertion: emitted just outside the face, the move
        // leg carries it in — x in [eps - v*dt, eps]
        REQUIRE(q.x[0] >= -q.v[0] * 1e-4f - 1e-6f);
        REQUIRE(q.x[0] <= 1e-6f * g.dx[0] + 1e-7f);
        REQUIRE(q.v[0] > 0.f);                            // inward +x flux
    }
    cudaFree(dc); cudaFree(df);
}

TEST_CASE("sort_by_cell: CSR ranges are consistent", "[gpu]") {
    const auto g = unit_grid();
    const Index n = g.n_cells * 8;
    DevParticles P(n), ALT(n);
    DevScratch S(n, g.n_cells);
    Ops::init(P.p, n, 8, g, n2_table(), 300.0,
              {0.f,0.f,0.f}, 0.0, SurfTable{}, 99, 0);

    Ops::sort_by_cell(P.p, ALT.p, n, g, S.sc, 0);
    CK(cudaDeviceSynchronize());

    auto h = ALT.get(n);                                  // sorted lands in alt
    std::vector<Index> off(g.n_cells + 1);
    CK(cudaMemcpy(off.data(), S.sc.cell_off,
                  off.size() * sizeof(Index), cudaMemcpyDeviceToHost));

    REQUIRE(off[0] == 0);
    REQUIRE(off[g.n_cells] == n);
    for (Index c = 0; c < g.n_cells; ++c) {
        REQUIRE(off[c] <= off[c+1]);
        for (Index i = off[c]; i < off[c+1]; ++i)
            REQUIRE(g.locate(h[i].x) == c);
    }
}

TEMPLATE_TEST_CASE("collide conserves momentum and energy", "[gpu]",
                   collision::VhsMonatomic, collision::VhsLb, collision::VssLb) {
    using OpsT = GasDynamicsGpuSolver<TestType>;
    const auto g = unit_grid();
    const Index n = g.n_cells * 16;
    const auto gas = n2_table();
    DevParticles P(n), ALT(n);
    DevScratch S(n, g.n_cells);
    OpsT::init(P.p, n, 16, g, gas, 300.0, {50.f,0.f,0.f},
               0.0, SurfTable{}, 5, 0);

    auto totals = [&](const SimulationParticle* src, double& mom, double& e) {
        std::vector<SimulationParticle> h(n);
        CK(cudaMemcpy(h.data(), src, n * sizeof(SimulationParticle),
                      cudaMemcpyDeviceToHost));
        double m0 = 0, m1 = 0, e0 = 0;
        for (const auto& q : h) {
            m0 += q.v[0]; m1 += q.v[1];
            e0 += 0.5 * gas.mass_avg * q.v.normSquared() + q.e_rot + q.e_vib;
        }
        mom = m0 + m1; e = e0;
    };
    double p0, e0; totals(P.p, p0, e0);

    OpsT::sort_by_cell(P.p, ALT.p, n, g, S.sc, 0);
    for (int s = 0; s < 5; ++s)
        OpsT::collide(ALT.p, S.sc, g, gas, 1e17, 1e-5, 11, s, 0);
    CK(cudaDeviceSynchronize());

    double p1, e1; totals(ALT.p, p1, e1);
    REQUIRE_THAT(p1, WithinRel(p0, 2e-4));
    REQUIRE_THAT(e1, WithinRel(e0, 2e-4));

    std::vector<CellSamplingAccumulator> acc(g.n_cells);
    CK(cudaMemcpy(acc.data(), S.sc.accum,
                  acc.size() * sizeof(CellSamplingAccumulator), cudaMemcpyDeviceToHost));
    Index ncoll = 0;
    for (const auto& a : acc) ncoll += a.ncoll;
    REQUIRE(ncoll > 0);
}

TEST_CASE("sample + macro produce sane fields", "[gpu]") {
    const auto g = unit_grid();
    const Index n = g.n_cells * 40;
    const auto gas = n2_table();
    DevParticles P(n), ALT(n);
    DevScratch S(n, g.n_cells);
    Ops::init(P.p, n, 40, g, gas, 300.0, {0.f,0.f,0.f},
              0.0, SurfTable{}, 3, 0);
    Ops::sort_by_cell(P.p, ALT.p, n, g, S.sc, 0);
    CK(cudaDeviceSynchronize());

    Real* fields;
    CK(cudaMalloc(&fields, macroscopicFieldCount * g.n_cells * sizeof(Real)));

    for (int k = 0; k < 10; ++k)
        Ops::sample(ALT.p, S.sc, g.n_cells, 0);
    Ops::macro(S.sc.accum, fields, g.n_cells, 1e10, g.cell_vol,
               gas, 10, S.sc.flow_frac, 0);
    CK(cudaDeviceSynchronize());

    std::vector<Real> F(macroscopicFieldCount * g.n_cells);
    CK(cudaMemcpy(F.data(), fields, F.size() * sizeof(Real),
                  cudaMemcpyDeviceToHost));
    const Real dens_expect = 40.0 * 1e10 / g.cell_vol;
    Real ux_mean = 0;
    for (Index c = 0; c < g.n_cells; ++c) {
        REQUIRE_THAT(F[macroscopicFieldCount*c + 0], WithinRel(dens_expect, 0.30));
        REQUIRE(F[macroscopicFieldCount*c + 1] > 200.0);            // T_tr ~ 300K
        REQUIRE(F[macroscopicFieldCount*c + 1] < 450.0);
        ux_mean += F[macroscopicFieldCount*c + 2];
        REQUIRE(F[macroscopicFieldCount*c + 5] > 0.0);              // T_rot sampled
        REQUIRE(F[macroscopicFieldCount*c + 6] > 0.0);              // T_vib sampled
    }
    REQUIRE_THAT(ux_mean / g.n_cells, WithinAbs(0.0, 25.0));
    std::vector<CellSamplingAccumulator> acc(g.n_cells);
    CK(cudaMemcpy(acc.data(), S.sc.accum,
                  acc.size() * sizeof(CellSamplingAccumulator), cudaMemcpyDeviceToHost));
    for (const auto& a : acc) REQUIRE(a.n == 0.0);

    cudaFree(fields);
}

// ------------------------------------------------------ analytic bodies ----

namespace {

SurfTable one_body(SurfaceShape sh, const float c[3], const float axes[3],
                   const float quat[4] = nullptr, float alpha = 0.f) {
    SurfTable t{};
    ImmersedBody b{};
    b.shape = static_cast<std::uint8_t>(sh);
    for (int i = 0; i < 3; ++i) {
        b.center[i] = c[i];
        b.inv_axes2[i] = axes[i] > 0.f ? 1.f / (axes[i] * axes[i]) : 0.f;
        b.vel[i] = 0.f;
    }
    b.max_axis = 0.f;
    for (int i = 0; i < 3; ++i)
        if (axes[i] > 0.f) b.max_axis = std::max(b.max_axis, axes[i]);
    b.quat[0] = 1.f;
    if (quat) for (int i = 0; i < 4; ++i) b.quat[i] = quat[i];
    b.T = 300.f; b.alpha = alpha;
    t.body[0] = b; t.n = 1;
    return t;
}

std::array<BoundaryKind,6> no_phys{};   // all faces internal: only bodies interact

} // namespace

TEST_CASE("move: specular sphere reflects at the contact point", "[gpu]") {
    const auto g = unit_grid();
    // sphere r=0.2 at the cube centre; particle approaches the south pole
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    const auto surf = one_body(SurfaceShape::Sphere, c, a);

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.1f, 0.5f};                 // 0.2 below the south pole
    h[0].v = {0.f, 100.f, 0.f};
    h[0].flag = 0;
    P.put(h);

    // dt = 4e-3 -> flight 0.4; contact at y=0.3 (t=0.5), then back down 0.2
    Ops::move(P.p, 1, 4e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE(h[0].flag == 0);
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.1, 1e-5));
    REQUIRE_THAT(h[0].v[1], WithinAbs(-100.0, 1e-3));
}

TEST_CASE("move: ellipsoid specular, hit point follows the long axis",
          "[gpu]") {
    const auto g = unit_grid();
    // axes (0.1, 0.2, 0.1): approaching +y hits at y = 0.5 - 0.2 = 0.3
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.1f, 0.2f, 0.1f};
    const auto surf = one_body(SurfaceShape::Ellipsoid, c, a);

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.1f, 0.5f};
    h[0].v = {0.f, 100.f, 0.f};
    P.put(h);
    Ops::move(P.p, 1, 4e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.1, 1e-5));
    REQUIRE_THAT(h[0].v[1], WithinAbs(-100.0, 1e-3));

    // rotate 90 deg about z: the short axis now faces the incoming particle
    const float s45 = std::sqrt(0.5f);
    const float q[4] = {s45, 0.f, 0.f, s45};
    const auto surfr = one_body(SurfaceShape::Ellipsoid, c, a, q);
    h[0].x = {0.5f, 0.1f, 0.5f}; h[0].v = {0.f, 100.f, 0.f};
    P.put(h);
    Ops::move(P.p, 1, 4e-3, g, bc_300(), no_phys, n2_table(),
              surfr, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    // contact now at y = 0.5 - 0.1 = 0.4 (t = 0.75); bounce back 0.1 -> 0.3
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.3, 1e-5));
    REQUIRE_THAT(h[0].v[1], WithinAbs(-100.0, 1e-3));
}

TEST_CASE("move: circle (extruded) reflects regardless of z", "[gpu]") {
    const auto g = unit_grid();
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.f};
    const auto surf = one_body(SurfaceShape::Circle, c, a);

    DevParticles P(4);
    std::vector<SimulationParticle> h(2);
    h[0].x = {0.5f, 0.1f, 0.9f};                 // high z, still hits cylinder
    h[0].v = {0.f, 100.f, 0.f};
    h[1].x = {0.9f, 0.1f, 0.5f};                 // off-axis, misses the circle
    h[1].v = {0.f, 100.f, 0.f};
    P.put(h);
    Ops::move(P.p, 2, 4e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(2);
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.1, 1e-5));    // bounced
    REQUIRE_THAT(h[0].v[1], WithinAbs(-100.0, 1e-3));
    REQUIRE_THAT(h[1].x[1], WithinAbs(0.5, 1e-5));    // flew through
    REQUIRE_THAT(h[1].v[1], WithinAbs(100.0, 1e-3));
}

TEST_CASE("move: particle starting inside a body is pushed out", "[gpu]") {
    const auto g = unit_grid();
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    const auto surf = one_body(SurfaceShape::Sphere, c, a);

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.55f, 0.5f};                // inside the sphere
    h[0].v = {0.f, 100.f, 0.f};                  // moving outward
    P.put(h);
    Ops::move(P.p, 1, 1e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    // radial push-out to y = 0.7, then free flight the full dt: y = 0.8
    REQUIRE(h[0].flag == 0);
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.8, 1e-4));
    REQUIRE_THAT(h[0].v[1], WithinAbs(100.0, 1e-3));
}

TEST_CASE("move: multi-bounce sphere -> wall -> sphere bound", "[gpu]") {
    auto g = unit_grid();
    g.phys_face[3] = 1;                                   // y+ specular wall
    std::array<BoundaryKind,6> kinds{};
    kinds[3] = BoundaryKind::WallSpecular;
    auto bc = bc_300();

    const float cc[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    const auto surf = one_body(SurfaceShape::Sphere, cc, a);

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.75f, 0.5f};                // just above the north pole
    h[0].v = {0.f, -100.f, 0.f};                 // dive onto the sphere
    P.put(h);
    // travel budget 1.0: sphere at y=0.7 (0.05) -> wall y=1 (0.3) ->
    // sphere y=0.7 (0.3) -> wall y=1 (0.3) -> down 0.05 -> ends y = 0.95
    Ops::move(P.p, 1, 1e-2, g, bc, kinds, n2_table(), surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE(h[0].flag == 0);
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.95, 1e-4));
    REQUIRE_THAT(h[0].v[1], WithinAbs(-100.0, 1e-3));
}

TEST_CASE("move: moving sphere sweeps a stationary particle", "[gpu]") {
    const auto g = unit_grid();
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    auto surf = one_body(SurfaceShape::Sphere, c, a);
    surf.body[0].vel[1] = -500.f;                    // descending at 500 m/s

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.2f, 0.5f};                     // outside, at rest
    h[0].v = {0.f, 0.f, 0.f};
    h[0].flag = 0;
    P.put(h);
    // dt = 3e-4: south pole (y=0.3) descends 0.15; it reaches the particle
    // at tau = (0.3-0.2)/500 = 2e-4 (s = 2/3).  Specular off a wall moving
    // at -500 gives v' = 2*vcm - v = -1000; the remaining 1e-4 s carries it
    // -0.1 -> y = 0.1.
    Ops::move(P.p, 1, 3e-4, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE(h[0].flag == 0);
    REQUIRE_THAT(h[0].v[1], WithinAbs(-1000.0, 1.0));
    REQUIRE_THAT(h[0].x[1], WithinAbs(0.1, 1e-3));
}

TEST_CASE("move: engulfed particle is pushed out, no kick when wall recedes",
          "[gpu]") {
    const auto g = unit_grid();
    const float c[3] = {0.32f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    auto surf = one_body(SurfaceShape::Sphere, c, a);
    surf.body[0].vel[0] = -400.f;                    // receding in -x

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.5f, 0.5f};                     // inside (0.18 < r)
    h[0].v = {0.f, 0.f, 0.f};
    h[0].flag = 0;
    P.put(h);
    // radial push-out to the +x surface point 0.32+0.2 = 0.52; the wall
    // recedes so the relative velocity is outward -> push only, no kick.
    Ops::move(P.p, 1, 1e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE(h[0].flag == 0);
    REQUIRE_THAT(h[0].x[0], WithinAbs(0.52, 1e-4));
    REQUIRE_THAT(h[0].v[0], WithinAbs(0.0, 1e-3));
}

TEST_CASE("move: on-surface contact with an advancing wall kicks to 2*vcm",
          "[gpu]") {
    const auto g = unit_grid();
    const float c[3] = {0.3f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    auto surf = one_body(SurfaceShape::Sphere, c, a);
    surf.body[0].vel[0] = 400.f;                     // advancing in +x

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.5f, 0.5f};                     // on the +x pole at t=0
    h[0].v = {0.f, 0.f, 0.f};
    h[0].flag = 0;
    P.put(h);
    // t=0 contact handled in the fix-up: v' = 2*vcm = 800; dt=5e-4 -> +0.4
    Ops::move(P.p, 1, 5e-4, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE(h[0].flag == 0);
    REQUIRE_THAT(h[0].v[0], WithinAbs(800.0, 1.0));
    REQUIRE_THAT(h[0].x[0], WithinAbs(0.9, 1e-3));
}

TEST_CASE("move: spinning cylinder — specular keeps tangential, "
          "diffuse picks up omega x r", "[gpu]") {
    const auto g = unit_grid();
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.f};
    auto surf = one_body(SurfaceShape::Circle, c, a);
    surf.body[0].omega[2] = 1000.f;                  // spin about z: |vwall|=200

    // specular (alpha=0): tangential relative component is preserved, so
    // the reflected particle does NOT pick up the wall's rotation.
    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.75f, 0.5f, 0.5f};                    // 0.05 out from the pole
    h[0].v = {-100.f, 0.f, 0.f};
    h[0].flag = 0;
    P.put(h);
    // travel 0.1: contact at x=0.7 (s=0.5); vwall=(0,200,0) is purely
    // tangential — specular flips only the normal component:
    // v' = (100, 0, 0), then flies +0.05 -> x = 0.75.
    Ops::move(P.p, 1, 1e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE_THAT(h[0].v[0], WithinAbs(100.0, 1e-2));
    REQUIRE_THAT(h[0].v[1], WithinAbs(0.0, 1e-2));
    REQUIRE_THAT(h[0].x[0], WithinAbs(0.75, 1e-3));

    // diffuse (alpha=1): post-hit velocity ~ wall frame Maxwellian —
    // ensemble mean tangential component = omega x r = (0, 200, 0).
    surf.body[0].alpha = 1.f;
    constexpr Index N = 8192;
    DevParticles Q(N);
    std::vector<SimulationParticle> hh(N);
    for (auto& q : hh) {
        q.x = {0.71f, 0.5f, 0.5f};
        q.v = {-100.f, 0.f, 0.f};
        q.flag = 0;
    }
    Q.put(hh);
    Ops::move(Q.p, N, 1e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    hh = Q.get(N);
    double mvx = 0, mvy = 0;
    for (const auto& q : hh) { mvx += q.v[0]; mvy += q.v[1]; }
    mvx /= N; mvy /= N;
    // sigma_w ~ 298 m/s -> ensemble error ~3.3; keep generous bounds
    REQUIRE(mvy > 170.0); REQUIRE(mvy < 230.0);      // ~ omega*r = 200
    REQUIRE(mvx > 300.0); REQUIRE(mvx < 450.0);      // ~ sigma*sqrt(pi/2)
}

// ------------------------------------------------------- two-way coupling --

/// Device body-impulse accumulator [6*MaxB], zeroed on construction.
struct DevBodyFt {
    double* p = nullptr;
    DevBodyFt() {
        CK(cudaMalloc(&p, 6 * kMaxBodies * sizeof(double)));
        CK(cudaMemset(p, 0, 6 * kMaxBodies * sizeof(double)));
    }
    ~DevBodyFt() { cudaFree(p); }
    DevBodyFt(const DevBodyFt&) = delete;
    DevBodyFt& operator=(const DevBodyFt&) = delete;
    std::vector<double> get() const {
        std::vector<double> h(6 * kMaxBodies);
        CK(cudaMemcpy(h.data(), p, h.size() * sizeof(double),
                      cudaMemcpyDeviceToHost));
        return h;
    }
};

TEST_CASE("coupling: specular head-on bounce transfers 2*m*v impulse", "[gpu]") {
    const auto g = unit_grid();
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    const auto surf = one_body(SurfaceShape::Sphere, c, a);   // alpha = 0
    DevBodyFt ft;
    const double m = preset::N2.mass, fn = 10.0;

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.9f, 0.5f};
    h[0].v = {0.f, -100.f, 0.f};
    P.put(h);
    Ops::move(P.p, 1, 4e-3, g, bc_300(), no_phys, n2_table(),
              surf, fn, ft.p, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    const auto J = ft.get();
    // v_before - v_after = (0,-200,0) -> body pushed in -y, torque ~0
    REQUIRE_THAT(J[0], WithinAbs(0.0, 1e-30));
    REQUIRE_THAT(J[1], WithinRel(-200.0 * m * fn, 1e-6));
    REQUIRE_THAT(J[2], WithinAbs(0.0, 1e-30));
    for (int d = 3; d < 6; ++d)
        REQUIRE_THAT(J[d], WithinAbs(0.0, 1e-30));   // head-on: no torque
}

TEST_CASE("coupling: tally is self-consistent with v_before-v_after", "[gpu]") {
    // Off-centre specular hit on an ellipse -> nonzero torque.  The exact
    // contact point is solved on the host; the tally must equal
    // m*fn*(v0-v1) and lever x dp for the READ-BACK post-hit velocity —
    // self-consistent regardless of the response law details.
    const auto g = unit_grid();
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.3f, 0.1f, 0.f};
    const auto surf = one_body(SurfaceShape::Ellipse, c, a);  // alpha = 0
    DevBodyFt ft;
    const double m = preset::N2.mass, fn = 5.0;

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.62f, 0.9f, 0.5f};                  // dive onto the ellipse
    h[0].v = {0.f, -100.f, 0.f};
    P.put(h);
    Ops::move(P.p, 1, 4e-3, g, bc_300(), no_phys, n2_table(),
              surf, fn, ft.p, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    REQUIRE(h[0].v[1] > 0.0);                      // reflected
    const auto J = ft.get();
    const double v0[3] = {0.0, -100.0, 0.0};
    for (int d = 0; d < 3; ++d)
        REQUIRE_THAT(J[d], WithinAbs(m * fn * (v0[d] - h[0].v[d]),
                                     m * fn * 3.0));
    REQUIRE(J[1] < 0.0);                           // body pushed in -y
    // contact point: entry on (x-0.5)^2/0.09 + (y-0.5)^2/0.01 = 1, x = 0.62
    const double yc = 0.5 + 0.1 *
        std::sqrt(1.0 - (0.12*0.12)/(0.3*0.3));
    const double lever[3] = {0.62 - 0.5, yc - 0.5, 0.0};
    const double tz = lever[0]*J[1] - lever[1]*J[0];
    REQUIRE_THAT(J[5], WithinRel(tz, 1e-4));
    REQUIRE(J[5] != 0.0);                          // off-centre -> torque
    // z-extruded ellipse has lever[2] = 0 even when particle z != center[2]
    CHECK_THAT(J[3], WithinAbs(0.0, 1e-30));
    CHECK_THAT(J[4], WithinAbs(0.0, 1e-30));
}

TEST_CASE("coupling: two bounces in one step tally twice", "[gpu]") {
    auto g = unit_grid();
    g.phys_face[3] = 1;                            // y+ specular wall
    std::array<BoundaryKind,6> kinds{};
    kinds[3] = BoundaryKind::WallSpecular;
    auto bc = bc_300();

    const float cc[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    const auto surf = one_body(SurfaceShape::Sphere, cc, a);
    DevBodyFt ft;
    const double m = preset::N2.mass, fn = 1.0;

    DevParticles P(4);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.5f, 0.75f, 0.5f};
    h[0].v = {0.f, -100.f, 0.f};
    P.put(h);
    // same ping-pong as the multi-bounce test: two sphere contacts
    Ops::move(P.p, 1, 1e-2, g, bc, kinds, n2_table(),
              surf, fn, ft.p, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    const auto J = ft.get();
    REQUIRE_THAT(J[1], WithinRel(-400.0 * m * fn, 1e-6));
}

TEST_CASE("flow_frac: sphere cuts the containing cell only", "[gpu]") {
    const auto g = unit_grid();          // 4^3 cells, dx = 0.25 over [0,1]
    // r = 0.10 centred in cell (0,0,0): the 4x4x4 subpoints sit at
    // {1/8, 3/8, 5/8, 7/8}*dx ->offsets {+-0.03125, +-0.09375} from 0.125.
    // Inside r=0.10: all 8 inner (3*0.03125^2 = 0.00293 < 0.01) plus the 24
    // with one 0.09375 and two 0.03125 coords (0.00879+0.00195 = 0.01074 > 0.01
    // -> outside!).  So exactly 8/64 = 1/8 are inside -> ff = 7/8.
    const float c[3] = {0.125f, 0.125f, 0.125f};
    const float a[3] = {0.10f, 0.10f, 0.10f};
    const auto surf = one_body(SurfaceShape::Sphere, c, a);

    float* ff;
    CK(cudaMalloc(&ff, g.n_cells * sizeof(float)));
    Ops::flow_frac(ff, g, surf, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> h(static_cast<std::size_t>(g.n_cells));
    CK(cudaMemcpy(h.data(), ff, h.size() * sizeof(float),
                  cudaMemcpyDeviceToHost));
    cudaFree(ff);

    CHECK_THAT(h[0], WithinAbs(56.f / 64.f, 1e-6f));
    for (Index i = 1; i < g.n_cells; ++i)
        CHECK(h[i] == 1.f);
}

TEST_CASE("flow_frac: periodic body image cuts cells on the opposite boundary",
          "[gpu]") {
    auto g = unit_grid();                // [0,1]^3, 4^3 cells, dx=0.25
    for (int f = 0; f < 6; ++f) g.wrap_face[f] = true;
    // Sphere centred at x=0.02 (near x=0 periodic face) with r=0.18: its +x
    // periodic image at x=1.02 intrudes into the x+ boundary cell (ix=3,
    // x in [0.75, 1.0]) around y=0.125, z=0.125.
    const float c[3] = {0.02f, 0.125f, 0.125f};
    const float a[3] = {0.18f, 0.18f, 0.18f};
    const auto surf = one_body(SurfaceShape::Sphere, c, a);

    float* ff;
    CK(cudaMalloc(&ff, g.n_cells * sizeof(float)));
    Ops::flow_frac(ff, g, surf, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> h(static_cast<std::size_t>(g.n_cells));
    CK(cudaMemcpy(h.data(), ff, h.size() * sizeof(float),
                  cudaMemcpyDeviceToHost));
    cudaFree(ff);

    CHECK(h[0] < 1.f);                   // primary cuts cell (0,0,0)
    CHECK(h[3] < 1.f);                   // periodic image cuts cell (3,0,0)
}

TEST_CASE("move: STL cube edge hit reflects with exact face normal", "[gpu]") {
    // Build a unit cube [-0.2, 0.2]^3 centred at (0.5, 0.5, 0.5) with a
    // deliberately coarse SDF (dx = 0.20) so the SDF gradient near the
    // (+x, +y) edge is ~45 deg off the true +x face normal.
    const float a = -0.2f, b = 0.2f;
    const std::vector<float> tris = {
        b,a,a, b,b,a, b,b,b,   b,a,a, b,b,b, b,a,b,
        a,a,a, a,b,b, a,b,a,   a,a,a, a,a,b, a,b,b,
        a,b,a, a,b,b, b,b,b,   a,b,a, b,b,b, b,b,a,
        a,a,a, b,a,a, b,a,b,   a,a,a, b,a,b, a,a,b,
        a,a,b, b,a,b, b,b,b,   a,a,b, b,b,b, a,b,b,
        a,a,a, a,b,a, b,b,a,   a,a,a, b,b,a, b,a,a,
    };
    const auto m = surf::build_sdf(tris, 0.20f);

    float* d_sdf; int* d_voff; int* d_vtri; float* d_tris;
    CK(cudaMalloc(&d_sdf,  m.sdf.size() * sizeof(float)));
    CK(cudaMalloc(&d_voff, m.vox_off.size() * sizeof(int)));
    CK(cudaMalloc(&d_vtri, m.vox_tris.size() * sizeof(int)));
    CK(cudaMalloc(&d_tris, m.tris.size() * sizeof(float)));
    CK(cudaMemcpy(d_sdf,  m.sdf.data(),  m.sdf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_voff, m.vox_off.data(), m.vox_off.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vtri, m.vox_tris.data(), m.vox_tris.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tris, m.tris.data(), m.tris.size() * sizeof(float), cudaMemcpyHostToDevice));

    SurfTable surf{};
    ImmersedBody bd{};
    bd.shape = static_cast<std::uint8_t>(SurfaceShape::Stl);
    bd.center[0] = 0.5f; bd.center[1] = 0.5f; bd.center[2] = 0.5f;
    for (int i = 0; i < 3; ++i) { bd.sdf_n[i] = m.n[i]; bd.sdf_lo[i] = m.lo[i]; }
    bd.sdf_dx = m.dx; bd.max_axis = m.max_axis; bd.ntris = m.ntris;
    bd.sdf = d_sdf; bd.vox_off = d_voff; bd.vox_tris = d_vtri; bd.tris = d_tris;
    bd.quat[0] = 1.f; bd.T = 300.f; bd.alpha = 0.f;    // specular
    surf.body[0] = bd; surf.n = 1;

    // Particle flies in -x just inside the y=+0.2 edge (y = 0.695) onto the
    // x+ = 0.7 face: specular bounce must reverse vx cleanly with vy = 0.
    DevParticles P(1);
    std::vector<SimulationParticle> h(1);
    h[0].x = {0.8f, 0.695f, 0.5f};
    h[0].v = {-100.f, 0.f, 0.f};
    h[0].flag = 0;
    P.put(h);

    const auto g = unit_grid();
    Ops::move(P.p, 1, 2e-3, g, bc_300(), no_phys, n2_table(),
              surf, 1.0, nullptr, 7, 0, 0);
    CK(cudaDeviceSynchronize());
    h = P.get(1);
    CHECK_THAT(h[0].v[0], WithinAbs(100.0, 1e-3));
    CHECK_THAT(h[0].v[1], WithinAbs(0.0,   1e-3));
    CHECK_THAT(h[0].x[0], WithinAbs(0.8,   1e-4));

    cudaFree(d_sdf); cudaFree(d_voff); cudaFree(d_vtri); cudaFree(d_tris);
}

TEST_CASE("flow_frac: STL cube matches analytic cut-cell total volume",
          "[gpu][stl]") {
    const auto g = unit_grid();          // 4^3 cells, dx = 0.25 over [0,1]^3
    // Cube [-0.24, 0.24]^3 centred at (0.5, 0.5, 0.5): sub-sample coords
    // relative to 0.5 are +-{0.03125, 0.09375, 0.15625, 0.21875} inside and
    // +-0.28125 outside -> 8^3 / 16^3 = 0.125.
    const float a = -0.24f, b = 0.24f;
    const std::vector<float> tris = {
        b,a,a, b,b,a, b,b,b,   b,a,a, b,b,b, b,a,b,
        a,a,a, a,b,b, a,b,a,   a,a,a, a,a,b, a,b,b,
        a,b,a, a,b,b, b,b,b,   a,b,a, b,b,b, b,b,a,
        a,a,a, b,a,a, b,a,b,   a,a,a, b,a,b, a,a,b,
        a,a,b, b,a,b, b,b,b,   a,a,b, b,b,b, a,b,b,
        a,a,a, a,b,a, b,b,a,   a,a,a, b,b,a, b,a,a,
    };
    const auto m = surf::build_sdf(tris, 0.03f);

    float* d_sdf; int* d_voff; int* d_vtri; float* d_tris;
    CK(cudaMalloc(&d_sdf,  m.sdf.size() * sizeof(float)));
    CK(cudaMalloc(&d_voff, m.vox_off.size() * sizeof(int)));
    CK(cudaMalloc(&d_vtri, m.vox_tris.size() * sizeof(int)));
    CK(cudaMalloc(&d_tris, m.tris.size() * sizeof(float)));
    CK(cudaMemcpy(d_sdf,  m.sdf.data(),  m.sdf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_voff, m.vox_off.data(), m.vox_off.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vtri, m.vox_tris.data(), m.vox_tris.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tris, m.tris.data(), m.tris.size() * sizeof(float), cudaMemcpyHostToDevice));

    SurfTable surf{};
    ImmersedBody bd{};
    bd.shape = static_cast<std::uint8_t>(SurfaceShape::Stl);
    bd.center[0] = 0.5f; bd.center[1] = 0.5f; bd.center[2] = 0.5f;
    for (int i = 0; i < 3; ++i) { bd.sdf_n[i] = m.n[i]; bd.sdf_lo[i] = m.lo[i]; }
    bd.sdf_dx = m.dx; bd.max_axis = m.max_axis; bd.ntris = m.ntris;
    bd.sdf = d_sdf; bd.vox_off = d_voff; bd.vox_tris = d_vtri; bd.tris = d_tris;
    bd.quat[0] = 1.f;
    surf.body[0] = bd; surf.n = 1;

    float* ff;
    CK(cudaMalloc(&ff, g.n_cells * sizeof(float)));
    Ops::flow_frac(ff, g, surf, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> h(static_cast<std::size_t>(g.n_cells));
    CK(cudaMemcpy(h.data(), ff, h.size() * sizeof(float),
                  cudaMemcpyDeviceToHost));
    cudaFree(ff);
    cudaFree(d_sdf); cudaFree(d_voff); cudaFree(d_vtri); cudaFree(d_tris);

    double solid_vol = 0.0;
    for (float v : h) solid_vol += (1.0 - v) * g.cell_vol;
    // On a 4^3 grid with 4^3 sub-samples/cell, the sub-sample spacing is
    // 1/16 = 0.0625; [-0.22,0.22]^3 around 0.5 spans the 8 sub-samples per
    // axis at +-0.03125, +-0.09375, +-0.15625, +-0.21875 -> 8^3 / 16^3 = 0.125
    CHECK_THAT(solid_vol, WithinAbs(0.125, 1e-6));
}

TEST_CASE("init tgv: Taylor-Green velocity field statistics", "[gpu]") {
    const auto g = unit_grid();           // periodic unit cube [0,1]^3
    const Index n = g.n_cells * 200;
    DevParticles P(n);
    const auto gas = n2_table();
    const double U0 = 100.0;
    Ops::init(P.p, n, 200, g, gas, 300.0, {0.f,0.f,0.f}, U0,
              SurfTable{}, 11, 0);
    CK(cudaDeviceSynchronize());
    const auto h = P.get(n);

    // ensemble statistics over ~12.8k particles
    double mu = 0, mu2 = 0, mv = 0, mv2 = 0;
    for (const auto& q : h) {
        mu  += static_cast<double>(q.v[0]);
        mu2 += static_cast<double>(q.v[0]) * q.v[0];
        mv  += static_cast<double>(q.v[1]);
        mv2 += static_cast<double>(q.v[1]) * q.v[1];
    }
    mu /= h.size(); mv /= h.size();
    mu2 /= h.size(); mv2 /= h.size();
    // mean -> 0 (one full period); <u^2> = U0^2/8 + kT/m
    const double sig2 = kBoltzmann * 300.0 / preset::N2.mass;
    CHECK_THAT(mu, WithinAbs(0.0, 4.0));
    CHECK_THAT(mv, WithinAbs(0.0, 4.0));
    CHECK_THAT(mu2, WithinRel(U0*U0/8.0 + sig2, 0.03));
    CHECK_THAT(mv2, WithinRel(U0*U0/8.0 + sig2, 0.03));
}

// ------------------------------------------------- point-particle ----

/// Sort 4 hand-built particles (all in cell 0) and return the sorted
/// array + CSR offsets in `S`.
static void sort4(DevParticles& P, DevParticles& Q, const CartesianBlock& g,
                  DevScratch& S) {
    Ops::sort_by_cell(P.p, Q.p, 4, g, S.sc, 0);
    CK(cudaDeviceSynchronize());
}

TEST_CASE("pp_cellstate: moments, reservoirs and transport", "[gpu]") {
    const auto g = unit_grid();
    const auto gas = n2_table();
    DevScratch S(4, g.n_cells);
    DevParticles P(4), Q(4);
    const double m = preset::N2.mass, fn = 1e4;
    std::vector<SimulationParticle> h(4);
    const double vx[4] = {-10, 10, -5, 5};
    for (int i = 0; i < 4; ++i) {
        h[i] = SimulationParticle{};
        h[i].x = {0.05f + 0.01f * i, 0.1f, 0.1f};   // all in cell 0
        h[i].v = {static_cast<VReal>(vx[i]), 0.f, 0.f};
        h[i].species = 0; h[i].flag = 0; h[i].e_rot = 1e-21f;
    }
    P.put(h);
    sort4(P, Q, g, S);
    Ops::pp_cellstate(Q.p, S.sc, g, gas, fn, 0);
    CK(cudaDeviceSynchronize());
    std::vector<pp::GasCellMoments> cs(g.n_cells);
    CK(cudaMemcpy(cs.data(), S.sc.pp_cell,
                  g.n_cells * sizeof(pp::GasCellMoments),
                  cudaMemcpyDeviceToHost));
    const auto& s = cs[0];
    REQUIRE(s.n == 4);
    REQUIRE_THAT(s.u[0], WithinAbs(0.0, 1e-4));          // symmetric v
    REQUIRE_THAT(s.mmean, WithinRel(m, 1e-9));
    const double et2 = m * 250.0;                     // sum m|dv|^2
    REQUIRE_THAT(s.etr, WithinRel(0.5 * et2 * fn, 1e-6));
    REQUIRE_THAT(s.temp, WithinRel(et2 / (3 * 4 * kBoltzmann), 1e-6));
    REQUIRE_THAT(s.real_mass, WithinRel(4 * m * fn, 1e-9));
    REQUIRE_THAT(s.rho, WithinRel(4 * m * fn / g.cell_vol, 1e-6));
    REQUIRE_THAT(s.frac_th, WithinRel(0.6, 1e-9));       // N2: zeta_rot=2
    REQUIRE_THAT(s.frac_rot, WithinRel(0.4, 1e-9));
    REQUIRE_THAT(s.erot, WithinRel(4e-21 * fn, 1e-6));
    REQUIRE(s.mu > 0);                                // VSS transport
    REQUIRE(s.lambda > 0);
    REQUIRE_THAT(s.gamma_mix, WithinRel(1.4, 1e-6));     // diatomic cp mix
    REQUIRE(cs[1].n == 0);                            // empty cell zeroed
}

TEST_CASE("pp_feedback: impulse + energy bookkeeping", "[gpu]") {
    const auto g = unit_grid();
    const auto gas = n2_table();
    DevScratch S(4, g.n_cells);
    DevParticles P(4), Q(4);
    const double m = preset::N2.mass, fn = 1e4, dt = 1e-3;
    std::vector<SimulationParticle> h(4);
    const double vx[4] = {-10, 10, -5, 5};
    for (int i = 0; i < 4; ++i) {
        h[i] = SimulationParticle{};
        h[i].x = {0.05f + 0.01f * i, 0.1f, 0.1f};
        h[i].v = {static_cast<VReal>(vx[i]), 0.f, 0.f};
        h[i].species = 0; h[i].flag = 0; h[i].e_rot = 0.f;
    }
    P.put(h);
    sort4(P, Q, g, S);
    Ops::pp_cellstate(Q.p, S.sc, g, gas, fn, 0);
    CK(cudaDeviceSynchronize());

    // deposit: force +x on the gas of cell 0, no energy into the solid.
    // F small enough that |de_th| << 1e-4*etr -> Eq.(19) peculiar rescale.
    const double F = 1e-20;                           // N
    std::vector<pp::InterphaseDeposit> deps(1);
    deps[0].cell = 0; deps[0].f[0] = F;
    CK(cudaMemcpy(S.sc.pp_dep, deps.data(), sizeof(pp::InterphaseDeposit),
                  cudaMemcpyHostToDevice));
    Ops::pp_feedback(Q.p, S.sc, S.sc.pp_dep, 1, 1.0, dt, 0);
    CK(cudaDeviceSynchronize());
    const auto out = Q.get(4);

    // momentum: sum m*dv == dp (u=0 cell, thermal rescale is momentum-
    // neutral about the mean)
    const double dp = F * dt;
    const double du = dp / (4 * m * fn);
    double smx = 0;
    for (const auto& q : out) smx += m * static_cast<double>(q.v[0]);
    REQUIRE_THAT(smx, WithinRel(dp / fn, 1e-6));

    // thermal rescale: de_th = frac_th * (-0.5*M*du^2), phi^2 = 1+de_th/etr
    const double etr0 = 0.5 * m * 250.0 * fn;
    const double de_th = 0.6 * (-0.5 * 4 * m * fn * du * du);
    const double phi2 = 1.0 + de_th / etr0;
    double etr1 = 0;
    double ubar = 0;
    for (const auto& q : out) ubar += m * static_cast<double>(q.v[0]);
    ubar /= 4 * m;
    for (const auto& q : out) {
        const double dv = static_cast<double>(q.v[0]) - ubar;
        etr1 += m * dv * dv;
    }
    etr1 = 0.5 * etr1 * fn;
    REQUIRE_THAT(etr1, WithinRel(etr0 * phi2, 1e-3));

    // degenerate cell: single particle, etr ~ 0 -> scale-from-zero path
    // must not produce a NaN/absurd kick
    DevParticles P1(1), Q1(1);
    DevScratch S1(1, g.n_cells);
    std::vector<SimulationParticle> h1(1);
    h1[0] = SimulationParticle{};
    h1[0].x = {0.4f, 0.4f, 0.4f}; h1[0].v = {3.f, 0.f, 0.f};
    h1[0].species = 0; h1[0].flag = 0;
    P1.put(h1);
    Ops::sort_by_cell(P1.p, Q1.p, 1, g, S1.sc, 0);
    CK(cudaDeviceSynchronize());
    Ops::pp_cellstate(Q1.p, S1.sc, g, gas, fn, 0);
    std::vector<pp::InterphaseDeposit> d1(1);
    // locate the real cell for x=0.4: (1,1,1) -> 1+4+16=21;
    // nonzero dke routes the degenerate cell through scale-from-zero
    d1[0].cell = 21; d1[0].f[0] = F; d1[0].dke = 1e-25;
    CK(cudaMemcpy(S1.sc.pp_dep, d1.data(), sizeof(pp::InterphaseDeposit),
                  cudaMemcpyHostToDevice));
    Ops::pp_feedback(Q1.p, S1.sc, S1.sc.pp_dep, 1, 1.0, dt, 0);
    CK(cudaDeviceSynchronize());
    const auto o1 = Q1.get(1);
    REQUIRE(std::isfinite(static_cast<double>(o1[0].v[0])));
    REQUIRE(std::fabs(static_cast<double>(o1[0].v[0])) < 1e6);
}

TEST_CASE("pp_step_device: GPU-resident Singh drag + GSS heat + feedback conserves momentum and energy",
          "[gpu][pp]") {
    const auto g = unit_grid();
    const auto gas = n2_table();
    DevScratch S(4, g.n_cells);
    DevParticles P(4), Q(4);
    const double m = preset::N2.mass, fn = 1e16, dt_eff = 1e-6;
    std::vector<SimulationParticle> h(4);
    const double vx[4] = {150.0, 250.0, 180.0, 220.0};
    const double vy[4] = {-600.0, 600.0, 600.0, -600.0};
    for (int i = 0; i < 4; ++i) {
        h[i] = SimulationParticle{};
        h[i].x = {0.05f + 0.01f * i, 0.1f, 0.1f};
        h[i].v = {static_cast<VReal>(vx[i]), static_cast<VReal>(vy[i]), 0.f};
        h[i].species = 0; h[i].flag = 0; h[i].e_rot = 5e-21f;
    }
    P.put(h);
    sort4(P, Q, g, S);
    Ops::pp_cellstate(Q.p, S.sc, g, gas, fn, 0);

    pp::PointParticle pp0{};
    pp0.id = 1; pp0.type = 0; pp0.icell = 0; pp0.active = 1;
    pp0.x[0] = 0.1; pp0.x[1] = 0.1; pp0.x[2] = 0.1;
    pp0.radius = 2.5e-5;
    pp0.rho_mat = 2000.0;
    pp0.mass = pp0.rho_mat * M_PI * std::pow(2.0 * pp0.radius, 3) / 6.0;
    pp0.moment = 0.4 * pp0.mass * pp0.radius * pp0.radius;
    pp0.temp = 250.0;
    pp0.cp = 800.0;
    CK(cudaMemcpy(S.sc.pp_pts, &pp0, sizeof(pp0), cudaMemcpyHostToDevice));
    CK(cudaMemset(S.sc.pp_diag, 0, 4 * sizeof(double)));

    double gas_px0 = 0.0, gas_E0 = 0.0;
    for (const auto& q : h) {
        gas_px0 += m * fn * q.v[0];
        gas_E0  += (0.5 * m * q.v.normSquared() + q.e_rot) * fn;
    }
    const double pp_E0 = pp0.mass * pp0.cp * pp0.temp;

    std::array<BoundaryKind,6> kinds{};
    kinds.fill(BoundaryKind::Periodic);
    pp::PointParticleDeviceParameters prm{};
    prm.dt_eff = dt_eff; prm.fnum_s = 10.0;
    prm.sigma = 1.0; prm.surf_e = 1.0;
    prm.drag = 1; prm.heat = 1;
    prm.temperature = 1; prm.feedback = 1; prm.surf = 0; prm.dem = 0;

    Ops::pp_step_device(Q.p, S.sc, 1, g, kinds, gas, SurfTable{}, prm, false, 0);
    CK(cudaDeviceSynchronize());

    pp::PointParticle pp1{};
    double ddiag[4]{};
    CK(cudaMemcpy(&pp1, S.sc.pp_pts, sizeof(pp1), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ddiag, S.sc.pp_diag, 4 * sizeof(double), cudaMemcpyDeviceToHost));
    const auto out = Q.get(4);

    CHECK(pp1.v[0] > 0.0);
    CHECK(pp1.temp > pp0.temp);

    double gas_px1 = 0.0, gas_E1 = 0.0;
    for (const auto& q : out) {
        gas_px1 += m * fn * q.v[0];
        gas_E1  += (0.5 * m * q.v.normSquared() + q.e_rot) * fn;
    }
    const double pp_px1 = prm.fnum_s * pp1.mass * pp1.v[0];
    const double pp_E1  = prm.fnum_s * (0.5 * pp1.mass * (pp1.v[0]*pp1.v[0] +
                                                           pp1.v[1]*pp1.v[1] +
                                                           pp1.v[2]*pp1.v[2]) +
                                        pp1.mass * pp1.cp * pp1.temp);

    CHECK_THAT(gas_px1 + pp_px1, WithinRel(gas_px0, 1e-6));
    CHECK_THAT((gas_E1 - gas_E0) + (pp_E1 - prm.fnum_s * pp_E0),
               WithinAbs(0.0, 1e-12));
    CHECK_THAT(ddiag[0], WithinRel(pp_px1, 1e-6));
}

// ------------------------------------------------------ thermostat ----

/// Global peculiar-velocity rescale: init MB(800 K) with a uniform
/// drift, apply lam = sqrt(T0/Tbar), re-measure — the mean temperature
/// must be pinned to T0 exactly (S' = lam^2 S by construction) and the
/// per-cell bulk velocity th_u must be invariant (the transform
/// preserves every cell's momentum).
TEST_CASE("thermostat: rescale pins T, bulk field invariant", "[gpu]") {
    const auto g = unit_grid();
    const auto gas = n2_table();
    const Index ppc = 50;
    const Index n = g.n_cells * ppc;
    DevParticles P(n), Q(n);
    DevScratch S(n, g.n_cells);
    S.sc.th_u   = S.alloc<double>(3 * g.n_cells);
    S.sc.th_acc = S.alloc<double>(5);
    Ops::init(P.p, n, ppc, g, gas, 800.0, {100.f, 0.f, 0.f}, 0.0,
              SurfTable{}, 7, 0);
    Ops::sort_by_cell(P.p, Q.p, n, g, S.sc, 0);
    CK(cudaDeviceSynchronize());

    auto measure = [&]() {
        double acc[5];
        Ops::th_state(Q.p, S.sc, g, gas, 0);
        CK(cudaMemcpy(acc, S.sc.th_acc, 4 * sizeof(double),
                      cudaMemcpyDeviceToHost));
        return acc[1] / (3.0 * acc[0] * kBoltzmann);
    };
    auto bulk = [&]() {
        std::vector<double> u(3 * g.n_cells);
        CK(cudaMemcpy(u.data(), S.sc.th_u, u.size() * sizeof(double),
                      cudaMemcpyDeviceToHost));
        return u;
    };

    const double Thot = measure();
    CHECK_THAT(Thot, WithinRel(800.0, 0.05));
    const auto u1 = bulk();
    double mu1 = 0; for (int c = 0; c < g.n_cells; ++c) mu1 += u1[3*c];
    CHECK_THAT(mu1 / g.n_cells, WithinAbs(100.0, 15.0));  // mean drift

    const double lam = std::sqrt(300.0 / Thot);
    Ops::th_apply(Q.p, n, S.sc, lam, 1.0, 0);
    CK(cudaDeviceSynchronize());

    CHECK_THAT(measure(), WithinRel(300.0, 1e-5));
    const auto u2 = bulk();
    for (int c = 0; c < g.n_cells; ++c)
        for (int d = 0; d < 3; ++d)
            REQUIRE_THAT(u2[3*c+d], WithinAbs(u1[3*c+d], 1e-4));
}

/// Berendsen factor moves T partway: lam^2 = 1 + w(T0/T-1), w = dt/tau —
/// the device primitives give T' = T(1+w(T0/T-1)) exactly.
TEST_CASE("thermostat: berendsen partial step toward T0", "[gpu]") {
    const auto g = unit_grid();
    const auto gas = n2_table();
    const Index ppc = 50;
    const Index n = g.n_cells * ppc;
    DevParticles P(n), Q(n);
    DevScratch S(n, g.n_cells);
    S.sc.th_u   = S.alloc<double>(3 * g.n_cells);
    S.sc.th_acc = S.alloc<double>(5);
    Ops::init(P.p, n, ppc, g, gas, 800.0, {0.f, 0.f, 0.f}, 0.0,
              SurfTable{}, 5, 0);
    Ops::sort_by_cell(P.p, Q.p, n, g, S.sc, 0);
    CK(cudaDeviceSynchronize());

    double acc[5];
    Ops::th_state(Q.p, S.sc, g, gas, 0);
    CK(cudaMemcpy(acc, S.sc.th_acc, 4 * sizeof(double),
                  cudaMemcpyDeviceToHost));
    const double T0m = acc[1] / (3.0 * acc[0] * kBoltzmann);
    CHECK_THAT(T0m, WithinRel(800.0, 0.05));

    const double w = 0.25;                       // dt_eff/tau
    const double lam = std::sqrt(1.0 + w * (300.0 / T0m - 1.0));
    Ops::th_apply(Q.p, n, S.sc, lam, 1.0, 0);
    CK(cudaDeviceSynchronize());

    Ops::th_state(Q.p, S.sc, g, gas, 0);
    CK(cudaMemcpy(acc, S.sc.th_acc, 4 * sizeof(double),
                  cudaMemcpyDeviceToHost));
    const double T1 = acc[1] / (3.0 * acc[0] * kBoltzmann);
    // T' = lam^2 * T = T + w(T0 - T)
    CHECK_THAT(T1, WithinRel(T0m + w * (300.0 - T0m), 1e-5));
}

/// Hand-built cells: distinct per-cell bulk velocities, peculiar parts
/// and e_rot — verify per-cell momentum is preserved exactly and the
/// internal reservoir takes the linear r_int factor.
TEST_CASE("thermostat: per-cell momentum + internal factor", "[gpu]") {
    const auto g = unit_grid();
    const auto gas = n2_table();                 // N2: zeta_rot = 2
    DevScratch S(8, g.n_cells);
    S.sc.th_u   = S.alloc<double>(3 * g.n_cells);
    S.sc.th_acc = S.alloc<double>(5);
    DevParticles P(8), Q(8);
    const double m = preset::N2.mass;
    std::vector<SimulationParticle> h(8);
    const double pec[4] = {-10, 10, -5, 5};      // sums to 0 in each cell
    for (int i = 0; i < 8; ++i) {
        h[i] = SimulationParticle{};
        const int cell = i < 4 ? 0 : 1;
        const double ubulk = i < 4 ? 80.0 : -30.0;
        h[i].x = {0.05f + 0.01f*(i % 4) + (cell ? 0.25f : 0.f),
                  0.1f, 0.1f};
        h[i].v = {static_cast<VReal>(ubulk + pec[i % 4]), 0.f, 0.f};
        h[i].species = 0; h[i].flag = 0; h[i].e_rot = 2e-21f;
    }
    P.put(h);
    Ops::sort_by_cell(P.p, Q.p, 8, g, S.sc, 0);
    CK(cudaDeviceSynchronize());

    Ops::th_state(Q.p, S.sc, g, gas, 0);
    double acc[5];
    CK(cudaMemcpy(acc, S.sc.th_acc, 4 * sizeof(double),
                  cudaMemcpyDeviceToHost));
    CHECK(acc[0] == 8);
    // per cell et2 = m*250; Bessel x4/3 -> S = 2 * 250*m*4/3
    // (normalise to O(1): absolute margins of WithinRel on ~1e-20 sums
    // are below float ULP and can never be met)
    CHECK_THAT(acc[1] / m, WithinRel(2.0 * 250.0 * 4.0/3.0, 1e-6));
    CHECK_THAT(acc[2] / 2e-21, WithinRel(8.0, 1e-6));    // E_rot
    CHECK_THAT(acc[3], WithinRel(8 * 2.0, 1e-9));        // Z_rot

    // Trot = 2*ER/(ZR*kB) = 2e-21/kB ; r_int = T0/Trot
    const double Trot = 2.0 * acc[2] / (acc[3] * kBoltzmann);
    const double r_int = 300.0 / Trot;
    Ops::th_apply(Q.p, 8, S.sc, 0.5, r_int, 0);
    CK(cudaDeviceSynchronize());
    const auto out = Q.get(8);
    // sorted order: cell0 particles first. Per-cell momentum preserved.
    double s0 = 0, s1 = 0;
    for (int i = 0; i < 4; ++i) s0 += m * out[i].v[0];
    for (int i = 4; i < 8; ++i) s1 += m * out[i].v[0];
    CHECK_THAT(s0, WithinRel(4 * m * 80.0, 1e-6));
    CHECK_THAT(s1, WithinRel(4 * m * -30.0, 1e-6));
    for (const auto& q : out)
        CHECK_THAT(static_cast<double>(q.e_rot),
                   WithinRel(2e-21 * r_int, 1e-6));
    // peculiar velocities halved: |v - u| halves for every particle
    for (int i = 0; i < 8; ++i) {
        const double ubulk = i < 4 ? 80.0 : -30.0;
        const double c = static_cast<double>(out[i].v[0]) - ubulk;
        CHECK_THAT(c, WithinRel(0.5 * pec[i % 4], 1e-6));
    }
}

// --------------------------------------------------------- forcing ----

TEST_CASE("forcing modes: commensurate band + polarisation", "[gpu]") {
    const auto g = unit_grid();               // L = 1 cube
    const double k0 = 2.0 * M_PI;             // L_min = 1
    // chi = 0 -> every e must be solenoidal (e.k = 0)
    auto sol = fc::build_modes(g, 1.0, 3.0, 0.0, 64, 42);
    REQUIRE(!sol.empty());
    for (const auto& m : sol) {
        const double kk = std::sqrt(
            double(m.k[0])*m.k[0] + double(m.k[1])*m.k[1] +
            double(m.k[2])*m.k[2]);
        CHECK(kk >= 0.999 * k0);
        CHECK(kk <= 3.001 * k0);
        // commensurate: k_d * L / (2 pi) is an integer (L = 1)
        for (int d = 0; d < 3; ++d) {
            const double n = m.k[d] / k0;
            CHECK_THAT(n, WithinAbs(std::round(n), 1e-6));
        }
        const double ke = m.k[0]*m.e[0] + m.k[1]*m.e[1] + m.k[2]*m.e[2];
        CHECK_THAT(ke, WithinAbs(0.0, 1e-6));
        const double en = std::sqrt(
            double(m.e[0])*m.e[0] + double(m.e[1])*m.e[1] +
            double(m.e[2])*m.e[2]);
        CHECK_THAT(en, WithinRel(1.0, 1e-6));
    }
    // chi = 1 -> every e dilatational (e = k_hat)
    auto dil = fc::build_modes(g, 1.0, 3.0, 1.0, 64, 42);
    for (const auto& m : dil) {
        const double kk = std::sqrt(
            double(m.k[0])*m.k[0] + double(m.k[1])*m.k[1] +
            double(m.k[2])*m.k[2]);
        for (int d = 0; d < 3; ++d)
            CHECK_THAT(static_cast<double>(m.e[d]),
                       WithinRel(m.k[d] / kk, 1e-6));
    }
    // determinism: same seed -> identical table
    auto a = fc::build_modes(g, 1.0, 3.0, 0.3, 32, 7);
    auto b = fc::build_modes(g, 1.0, 3.0, 0.3, 32, 7);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].k[0] == b[i].k[0]);
        CHECK(a[i].phi == b[i].phi);
    }
}

/// Single hand-made mode e=+x, k=(2pi,0,0), phi=0: F(x) = cos(2 pi x).
/// Kick adds exactly Adt*F; ledger {M, Q, R} uses pre-kick v.
TEST_CASE("forcing kick: impulse and energy ledger", "[gpu]") {
    const auto g = unit_grid();
    const auto gas = n2_table();
    DevScratch S(4, g.n_cells);
    DevParticles P(4);
    const double m = preset::N2.mass;
    fc::Mode md{};
    md.k[0] = static_cast<float>(2.0 * M_PI);   // n=(1,0,0), L=1
    md.e[0] = 1.0f;
    CK(cudaMemcpy(S.sc.fc_modes, &md, sizeof(fc::Mode),
                  cudaMemcpyHostToDevice));
    std::vector<SimulationParticle> h(4);
    const double xs[4] = {0.05, 0.30, 0.55, 0.80};  // cell x-idx 0..3
    for (int i = 0; i < 4; ++i) {
        h[i] = SimulationParticle{};
        h[i].x = {static_cast<VReal>(xs[i]), 0.1f, 0.1f};
        h[i].v = {0.f, 0.f, 0.f};
        h[i].species = 0; h[i].flag = 0;
    }
    P.put(h);
    // Adt = 0.1 -> v' = 0.1 cos(2 pi x); v pre-kick = 0 -> Q = 0
    Ops::force_kick(P.p, 4, S.sc, gas, 1, 0.1f, 0);
    CK(cudaDeviceSynchronize());
    const auto out = P.get(4);
    for (int i = 0; i < 4; ++i)
        CHECK_THAT(static_cast<double>(out[i].v[0]),
                   WithinAbs(0.1 * std::cos(2.0 * M_PI * xs[i]), 1e-4));
    double acc[5];
    CK(cudaMemcpy(acc, S.sc.fc_acc, 4 * sizeof(double),
                  cudaMemcpyDeviceToHost));
    CHECK_THAT(acc[0] / m, WithinRel(4.0, 1e-9));
    CHECK_THAT(acc[1], WithinAbs(0.0, 1e-25));        // Q = sum m v.F = 0
    double rcos = 0;
    for (int i = 0; i < 4; ++i) {
        const double c = std::cos(2.0 * M_PI * xs[i]);
        rcos += m * c * c;
    }
    CHECK_THAT(acc[2], WithinRel(rcos, 1e-6));         // R = sum m F^2
    // injected KE this kick = 0.5*R*Adt^2 (Q term vanishes)
    double ke = 0;
    for (const auto& q : out)
        ke += 0.5 * m * double(q.v[0]) * q.v[0];
    CHECK_THAT(ke, WithinRel(0.5 * rcos * 0.01, 1e-4));
    // second kick: now Q = sum m v.F = sum m * 0.1*cos * cos = 0.1*R
    Ops::force_kick(P.p, 4, S.sc, gas, 1, 0.1f, 0);
    CK(cudaMemcpy(acc, S.sc.fc_acc, 4 * sizeof(double),
                  cudaMemcpyDeviceToHost));
    CHECK_THAT(acc[1], WithinRel(0.1 * rcos, 1e-4));
}

/// Constant-energetics amplitude: returned A satisfies
/// A*Q + (dt/2)*R*A^2 = eps*M exactly, incl. the cold-start Q ~ 0 limit.
TEST_CASE("forcing solve_A constant energetics", "[gpu]") {
    const double eps = 1e8, dt = 1e-7;
    const double Q = 1e-22, R = 2e-22, M = 4e-22;
    const double A = fc::solve_A(Q, R, M, eps, dt);
    CHECK(A > 0);
    CHECK_THAT(A * Q + 0.5 * dt * R * A * A, WithinRel(eps * M, 1e-12));
    // cold start: Q = 0 -> A = sqrt(2 eps M / (R dt))
    const double A0 = fc::solve_A(0.0, R, M, eps, dt);
    CHECK_THAT(A0, WithinRel(std::sqrt(2.0 * eps * M / (R * dt)), 1e-12));
    // degenerate guards
    CHECK(fc::solve_A(Q, 0.0, M, eps, dt) == 0.0);
    CHECK(fc::solve_A(Q, R, M, 0.0, dt) == 0.0);
}

/// OU phase diffusion: deterministic with the same rng seed, moves
/// phases, and leaves the field static at tau <= 0.
TEST_CASE("forcing OU phases", "[gpu]") {
    const auto g = unit_grid();
    auto modes = fc::build_modes(g, 1.0, 3.0, 0.0, 32, 7);
    auto keep = modes;
    std::mt19937_64 r1(99), r2(99);
    fc::ou_advance(modes, 1e-6, 1e-4, r1);
    bool moved = false;
    for (std::size_t i = 0; i < modes.size(); ++i)
        if (modes[i].phi != keep[i].phi) moved = true;
    CHECK(moved);
    // determinism: replay from the same table + rng -> same phases
    fc::ou_advance(keep, 1e-6, 1e-4, r2);
    for (std::size_t i = 0; i < modes.size(); ++i)
        CHECK(modes[i].phi == keep[i].phi);
    // tau <= 0: static
    fc::ou_advance(modes, 1e-6, 0.0, r1);
    for (std::size_t i = 0; i < modes.size(); ++i)
        CHECK(modes[i].phi == keep[i].phi);
}

// --------------------------------------------------- GPU-native AMR ----

namespace {

void alloc_amr_scratch(DevScratch& S, Index max_cells) {
    const Index max_nodes = 4 * max_cells;
    S.sc.amr_max_cells   = max_cells;
    S.sc.amr_max_nodes   = max_nodes;
    S.sc.amr_nodes       = S.alloc<Index>(max_nodes);
    S.sc.amr_node_parent = S.alloc<Index>(max_nodes);
    S.sc.amr_node_slot   = S.alloc<std::uint8_t>(max_nodes);
    S.sc.amr_leaves      = S.alloc<OctreeLeaf>(max_cells);
    S.sc.amr_leaves_alt  = S.alloc<OctreeLeaf>(max_cells);
    S.sc.accum_alt       = S.alloc<CellSamplingAccumulator>(max_cells);
    S.sc.amr_action      = S.alloc<std::int8_t>(max_cells);
    S.sc.amr_leaf_cnt    = S.alloc<Index>(max_cells);
    S.sc.amr_leaf_off    = S.alloc<Index>(max_cells + 1);
    S.sc.amr_node_cnt    = S.alloc<Index>(max_cells);
    S.sc.amr_node_off    = S.alloc<Index>(max_cells + 1);
}

} // namespace

TEST_CASE("amr 3-D octree: GPU-native multi-level refine, volume conservation, sort/collide, and coarsen back to root",
          "[gpu][amr]") {
    const auto g = unit_grid();                  // 4^3 = 64 root cells on [0,1]^3, dx=0.25
    const auto gas = n2_table();
    const Index max_cells = 1024;
    const Index n_part = 512;
    DevScratch S(n_part, max_cells);
    alloc_amr_scratch(S, max_cells);

    Ops::amr_init(S.sc, g, SurfTable{}, false, 0);
    CK(cudaDeviceSynchronize());
    REQUIRE(S.sc.amr_n_leaves == 64);

    // Refine root cell 0 ([0, 0.25]^3) to level 2 in two GPU-native passes:
    //   pass 1: 64 -> 63 + 8 = 71 leaves
    //   pass 2: 71 -> 63 + 64 = 127 leaves
    AdaptiveMeshParameters prm{};
    prm.max_level = 2;
    prm.is_2d     = 0;
    prm.n_boxes   = 1;
    prm.boxes[0]  = RefinementRegion{{0.01f, 0.01f, 0.01f}, {0.24f, 0.24f, 0.24f}, 2};

    REQUIRE(Ops::amr_adapt(S.sc, g, gas, SurfTable{}, prm, 1.0, 0, 0));
    REQUIRE(S.sc.amr_n_leaves == 71);
    REQUIRE(Ops::amr_adapt(S.sc, g, gas, SurfTable{}, prm, 1.0, 0, 0));
    REQUIRE(S.sc.amr_n_leaves == 127);
    // Third pass with the same target is a no-op
    CHECK_FALSE(Ops::amr_adapt(S.sc, g, gas, SurfTable{}, prm, 1.0, 0, 0));

    // Sum of flow_frac across all 127 leaves must equal 64.0 (total domain volume / V_root)
    std::vector<float> ff(static_cast<std::size_t>(S.sc.amr_n_leaves));
    CK(cudaMemcpy(ff.data(), S.sc.flow_frac, ff.size() * sizeof(float),
                  cudaMemcpyDeviceToHost));
    double ff_sum = 0.0;
    for (float v : ff) ff_sum += v;
    CHECK_THAT(ff_sum, WithinAbs(64.0, 1e-5));

    // Sort and collide particles across the multi-level octree: verify
    // momentum and energy conservation and fine-cell particle assignment
    DevParticles P(n_part), Q(n_part);
    Ops::init(P.p, n_part, n_part / g.n_cells, g, gas, 300.0,
              {50.f, -20.f, 10.f}, 0.0, SurfTable{}, 123, 0);
    Ops::sort_by_cell(P.p, Q.p, n_part, g, S.sc, 0);
    CK(cudaDeviceSynchronize());

    double d0[7]{}, d1[7]{};
    Ops::diagnostics(Q.p, n_part, S.sc, d0, 0);
    Ops::collide(Q.p, S.sc, g, gas, 1e15, 1e-5, 999, 1, 0);
    Ops::diagnostics(Q.p, n_part, S.sc, d1, 0);
    for (int k = 1; k <= 3; ++k)
        CHECK_THAT(d1[k], WithinRel(d0[k], 1e-5));
    const double E0 = d0[4] * preset::N2.mass + d0[5] + d0[6];
    const double E1 = d1[4] * preset::N2.mass + d1[5] + d1[6];
    CHECK_THAT(E1, WithinRel(E0, 1e-5));

    // Remove the refinement box -> two coarsening passes collapse 127 -> 71 -> 64
    prm.n_boxes = 0;
    REQUIRE(Ops::amr_adapt(S.sc, g, gas, SurfTable{}, prm, 1.0, 0, 0));
    CHECK(S.sc.amr_n_leaves == 71);
    REQUIRE(Ops::amr_adapt(S.sc, g, gas, SurfTable{}, prm, 1.0, 0, 0));
    CHECK(S.sc.amr_n_leaves == 64);
}

TEST_CASE("amr 2-D quadtree: GPU-native 1-to-4 surface refinement and coarsening",
          "[gpu][amr]") {
    // 4x4x1 2-D slab (16 root cells)
    CartesianBlock g = unit_grid();
    g.n_local[2] = g.n_global[2] = 1;
    g.dx[2] = 1.0; g.inv_dx[2] = 1.0;
    g.n_cells = 16;
    g.cell_vol = 0.25 * 0.25 * 1.0;

    const auto gas = n2_table();
    const Index max_cells = 512;
    DevScratch S(64, max_cells);
    alloc_amr_scratch(S, max_cells);

    // Extruded circle of radius 0.05 at the centre of cell (0,0,0) = (0.125, 0.125)
    const float c[3] = {0.125f, 0.125f, 0.5f};
    const float a[3] = {0.05f, 0.05f, 0.f};
    const auto surf = one_body(SurfaceShape::Circle, c, a);

    Ops::amr_init(S.sc, g, surf, true, 0);
    CK(cudaDeviceSynchronize());
    REQUIRE(S.sc.amr_n_leaves == 16);

    AdaptiveMeshParameters prm{};
    prm.max_level  = 2;
    prm.surf_level = 2;
    prm.surf_band  = 0.4f;     // only cell (0,0,0) is within the band
    prm.is_2d      = 1;        // 2-D quadtree: each split adds +3 leaves (1 -> 4)

    REQUIRE(Ops::amr_adapt(S.sc, g, gas, surf, prm, 1.0, 0, 0));
    CHECK(S.sc.amr_n_leaves == 19);              // 16 - 1 + 4 = 19
    REQUIRE(Ops::amr_adapt(S.sc, g, gas, surf, prm, 1.0, 0, 0));
    CHECK(S.sc.amr_n_leaves > 19);
    CHECK((S.sc.amr_n_leaves - 16) % 3 == 0);    // every quadtree split adds 3 leaves

    // Verify z dimension was NOT split on any leaf
    std::vector<OctreeLeaf> lfs(static_cast<std::size_t>(S.sc.amr_n_leaves));
    CK(cudaMemcpy(lfs.data(), S.sc.amr_leaves,
                  lfs.size() * sizeof(OctreeLeaf), cudaMemcpyDeviceToHost));
    for (const auto& lf : lfs)
        CHECK_THAT(lf.dx[2], WithinAbs(1.0f, 1e-6f));

    // Disable surface refinement -> coarsens back to 16 root cells
    prm.surf_level = 0;
    while (Ops::amr_adapt(S.sc, g, gas, surf, prm, 1.0, 0, 0)) {}
    CHECK(S.sc.amr_n_leaves == 16);
}

