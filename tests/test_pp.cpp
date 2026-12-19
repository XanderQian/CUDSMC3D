// tests/test_pp.cpp — host point-particle system: load, owner, drag
// sign, boundaries, feedback ledger, migration bookkeeping.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mpi.h>
#include <array>
#include <cstdio>
#include <fstream>
#include <cmath>

#include "multiphase/PointParticleSystem.hpp"

using namespace dsmc;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

/// 1 m cube, 4^3 cells, single rank owns everything.
CartesianBlock unit_grid() {
    CartesianBlock g{};
    for (int d = 0; d < 3; ++d) {
        g.glo[d] = 0; g.ghi[d] = 1;
        g.lo[d]  = 0; g.hi[d]  = 1;
        g.dx[d]  = 0.25; g.inv_dx[d] = 4.0;
        g.n_local[d] = 4; g.n_global[d] = 4; g.i0[d] = 0;
    }
    g.n_cells = 64;
    g.cell_vol = 0.015625;
    return g;
}

GasMixture n2_table() {
    GasMixture g{};
    g.sp[0] = preset::N2;
    g.cdf[0] = 1.0; g.n = 1;
    g.mass_avg = preset::N2.mass;
    return g;
}

/// Gas moving +x at 10 m/s; rho=1 kg/m3, T=300 K.  Transport fields are
/// only needed by the Singh model — the tests use a Cd table.
pp::GasCellMoments cell_at(double ux) {
    pp::GasCellMoments s{};
    s.n = 20; s.rho = 1.0; s.mmean = preset::N2.mass; s.temp = 300;
    s.u[0] = ux;
    s.real_mass = 0.01; s.etr = 1.0; s.erot = 0.5;
    s.frac_th = 0.6; s.frac_rot = 0.4;
    return s;
}

struct Tmp {
    std::string path;
    Tmp(const char* name, const std::string& body) {
        path = std::string(::getenv("TMPDIR") ? ::getenv("TMPDIR") : "/tmp")
               + "/" + name;
        std::ofstream(path) << body;
    }
    ~Tmp() { std::remove(path.c_str()); }
};

/// Single-rank cartesian communicator (dims passed to Sys::init must
/// match this communicator's topology).
MPI_Comm make_cart() {
    int ini = 0;
    MPI_Initialized(&ini);
    if (!ini) MPI_Init(nullptr, nullptr);
    MPI_Comm c;
    int dims[3] = {1,1,1}, per[3] = {1,1,1};
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, per, 0, &c);
    return c;
}

pp::PointParticleConfig base_cfg(const std::string& ppfile,
                    const std::string& tblfile) {
    pp::PointParticleConfig c;
    c.on = true; c.file = ppfile; c.every = 1;
    c.drag = 0; c.drag_table = tblfile;
    c.fnum_s = 1.0; c.smooth = 1; c.sigma = 1.0;
    c.surf = false;
    return c;
}

} // namespace

TEST_CASE("pp::Sys loads a file and assigns owner + icell", "[pp]") {
    const Tmp ppf("dsmc_pp.txt",
        "# id type x y z vx vy vz d T rho cp\n"
        "1 0 0.1 0.1 0.1  0 0 0  1e-5 300 500 800\n"
        "2 0 0.9 0.9 0.9  0 0 0  1e-5 300 500 800\n");
    const Tmp tbl("dsmc_cd.tbl", "0 2.0\n100 2.0\n");  // flat Cd = 2
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc;
    bc.fill(BoundaryKind::Periodic);
    SurfTable surf{};
    std::vector<surf::TriangulatedSurface> meshes;
    S.init(base_cfg(ppf.path, tbl.path), unit_grid(), dims, bc,
           make_cart(), surf, meshes, n2_table());
    REQUIRE(S.pts.size() == 2);
    REQUIRE(S.nactive == 2);
    // cell (0,0,0) for x=0.1, (3,3,3) -> 3+4*(3+4*3)=63
    REQUIRE(S.pts[0].icell == 0);
    REQUIRE(S.pts[1].icell == 63);
    REQUIRE_THAT(S.pts[0].mass,
                 WithinRel(500.0 * M_PI * 1e-15 / 6.0, 1e-9));
}

TEST_CASE("pp couple: gas drags the particle downstream", "[pp]") {
    const Tmp ppf("dsmc_pp.txt",
        "1 0 0.4 0.4 0.4  0 0 0  1e-5 300 500 800\n");
    const Tmp tbl("dsmc_cd.tbl", "0 2.0\n1e6 2.0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    S.init(base_cfg(ppf.path, tbl.path), unit_grid(), dims, bc,
           make_cart(), surf, meshes, n2_table());

    const int c = S.pts[0].icell;
    std::vector<int> cells{c};
    std::vector<pp::GasCellMoments> st{cell_at(10.0)};   // gas +x, pp at rest
    const auto deps = S.couple(1e-3, cells, st);

    // particle gained +x velocity; gas gets pushed -x
    REQUIRE(S.pts[0].v[0] > 0.0);
    REQUIRE(deps.size() == 1);
    REQUIRE(deps[0].cell == c);
    REQUIRE(deps[0].f[0] < 0.0);      // force ON GAS opposes +x flow
    // dke sign: gas accelerated the particle along +x -> work > 0
    REQUIRE(deps[0].dke > 0.0);
    // F = 0.5*rho*v^2*A*Cd: rho=1, v~10, A=pi*(5e-6)^2, Cd=2
    const double fd = 0.5 * 1.0 * 100.0 * M_PI * 25e-12 * 2.0;
    REQUIRE_THAT(-deps[0].f[0], WithinRel(fd, 0.05));
    // position advanced downstream
    REQUIRE(S.pts[0].x[0] > 0.4);
}

TEST_CASE("pp couple: periodic wrap and outflow kill", "[pp]") {
    const Tmp ppf("dsmc_pp.txt",
        "1 0 0.95 0.5 0.5  100 0 0  1e-5 300 500 800\n"
        "2 0 0.05 0.5 0.5  -100 0 0  1e-5 300 500 800\n");
    const Tmp tbl("dsmc_cd.tbl", "0 0\n1e9 0\n");       // Cd=0: no drag
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc;
    bc.fill(BoundaryKind::Periodic);
    bc[0] = bc[1] = BoundaryKind::Outlet;      // x faces are outflow
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    S.init(base_cfg(ppf.path, tbl.path), unit_grid(), dims, bc,
           make_cart(), surf, meshes, n2_table());

    std::vector<int> cells = S.needed_cells();
    std::vector<pp::GasCellMoments> st(cells.size(), cell_at(0.0));
    S.couple(1e-3, cells, st);           // dt_eff=1ms: |dx|=0.1 m
    // both crossed an x face -> dead
    REQUIRE(S.pts[0].active == 0);
    REQUIRE(S.pts[1].active == 0);
}

TEST_CASE("pp couple: pure periodic wrap keeps particle alive", "[pp]") {
    const Tmp ppf("dsmc_pp.txt",
        "1 0 0.95 0.5 0.5  100 0 0  1e-5 300 500 800\n");
    const Tmp tbl("dsmc_cd.tbl", "0 0\n1e9 0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    S.init(base_cfg(ppf.path, tbl.path), unit_grid(), dims, bc,
           make_cart(), surf, meshes, n2_table());
    std::vector<int> cells = S.needed_cells();
    std::vector<pp::GasCellMoments> st(cells.size(), cell_at(0.0));
    S.couple(1e-3, cells, st);
    REQUIRE(S.pts[0].active == 1);
    REQUIRE_THAT(S.pts[0].x[0], WithinAbs(0.05, 1e-9));  // -> 0.05
}

TEST_CASE("pp couple: specular bounce off an analytic body", "[pp]") {
    // sphere at (0.6,0.5,0.5) r=0.1; particle flying +x into it
    const Tmp ppf("dsmc_pp.txt",
        "1 0 0.4 0.5 0.5  100 0 0  1e-5 300 500 800\n");
    const Tmp tbl("dsmc_cd.tbl", "0 0\n1e9 0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    SurfTable surf{};
    surf.n = 1;
    surf.body[0].shape = static_cast<std::uint8_t>(SurfaceShape::Sphere);
    surf.body[0].center[0] = 0.6f; surf.body[0].center[1] = 0.5f;
    surf.body[0].center[2] = 0.5f;
    surf.body[0].inv_axes2[0] = surf.body[0].inv_axes2[1] =
        surf.body[0].inv_axes2[2] = 100.f;   // r=0.1
    surf.body[0].quat[0] = 1.f;
    std::vector<surf::TriangulatedSurface> meshes;
    auto c = base_cfg(ppf.path, tbl.path);
    c.surf = true; c.surf_e = 1.0;
    S.init(c, unit_grid(), dims, bc, make_cart(), surf, meshes,
           n2_table());
    std::vector<int> cells = S.needed_cells();
    std::vector<pp::GasCellMoments> st(cells.size(), cell_at(0.0));
    S.couple(2e-3, cells, st);   // 0.4 + 100*2e-3 = 0.6 -> into the ball
    // hit the sphere at x=0.5 and bounced back
    REQUIRE(S.pts[0].v[0] < 0.0);
    REQUIRE(S.pts[0].x[0] <= 0.51);
    REQUIRE(S.pts[0].active == 1);
}

TEST_CASE("pp couple: GSS heat transfer evolves particle T and books exact dint",
          "[pp][gss]") {
    // Cold particle (300 K) in hot N2 gas (600 K): Q_conv > 0 heats the
    // grain and deposits exact d.dint = m * cp * dT into the feedback ledger.
    const Tmp ppf("dsmc_pp_gss.txt",
        "1 0 0.4 0.4 0.4  0 0 0  5e-5 300 2000 800\n");
    const Tmp tbl("dsmc_cd_gss.tbl", "0 0\n1e6 0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    auto c = base_cfg(ppf.path, tbl.path);
    c.temperature = true;
    c.heat = 1;                // GSS analytic model
    S.init(c, unit_grid(), dims, bc, make_cart(), surf, meshes, n2_table());

    pp::GasCellMoments gs = cell_at(50.0);
    gs.temp = 600.0;
    gs.mu = 2.9e-5;
    gs.kappa = 0.044;
    gs.lambda = 1.0e-5;
    gs.gamma_mix = 1.4;
    gs.rsp = kBoltzmann / preset::N2.mass;
    gs.cpmix = 3.5 * gs.rsp;
    gs.prandtl = 0.72;
    gs.wmix = 0.74;
    gs.nrho[0] = gs.rho / preset::N2.mass;

    const double T0 = S.pts[0].temp;
    const double m  = S.pts[0].mass;
    const double cp = S.pts[0].cp;
    std::vector<int> cells{S.pts[0].icell};
    std::vector<pp::GasCellMoments> st{gs};
    const auto deps = S.couple(1e-4, cells, st);

    REQUIRE(deps.size() == 1);
    CHECK(S.pts[0].temp > T0);
    CHECK(deps[0].dint > 0.0);
    const double dE_grain = m * cp * (S.pts[0].temp - T0);
    CHECK_THAT(deps[0].dint, WithinRel(dE_grain, 1e-12));
    CHECK_THAT(S.cum_heat,   WithinRel(dE_grain, 1e-12));
}

TEST_CASE("pp DEM: head-on and oblique pair collision conserves momentum and spins grains",
          "[pp][dem]") {
    // Two d = 2 mm grains (r = 1 mm) overlapping by 0.2 mm along x with
    // approach speed and tangential relative velocity along y:
    //   grain 1 at x = 0.4991, v = (+1, +1, 0)
    //   grain 2 at x = 0.5009, v = (-1, -1, 0)
    const Tmp ppf("dsmc_pp_dem.txt",
        "1 0 0.4991 0.5 0.5   1.0  1.0 0.0  2.0e-3 300 2500 800\n"
        "2 0 0.5009 0.5 0.5  -1.0 -1.0 0.0  2.0e-3 300 2500 800\n");
    const Tmp tbl("dsmc_cd_dem.tbl", "0 0\n1e6 0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    auto c = base_cfg(ppf.path, tbl.path);
    c.dem = true;
    c.kn = 5.0e3; c.kt = 2.0e3;
    c.gn = 0.05;  c.gt = 0.02;
    c.mu = 0.4;
    S.init(c, unit_grid(), dims, bc, make_cart(), surf, meshes, n2_table());

    std::vector<int> cells = S.needed_cells();
    std::vector<pp::GasCellMoments> st(cells.size(), pp::GasCellMoments{});

    // Multi-step integration through the bounce
    for (int step = 0; step < 40; ++step)
        S.couple(1e-5, cells, st);

    // Total linear momentum must stay zero to machine precision
    const double px = S.pts[0].mass * S.pts[0].v[0] + S.pts[1].mass * S.pts[1].v[0];
    const double py = S.pts[0].mass * S.pts[0].v[1] + S.pts[1].mass * S.pts[1].v[1];
    CHECK_THAT(px, WithinAbs(0.0, 1e-15));
    CHECK_THAT(py, WithinAbs(0.0, 1e-15));

    // Normal spring repelled the pair: grain 1 now moves -x, grain 2 moves +x
    CHECK(S.pts[0].v[0] < 0.0);
    CHECK(S.pts[1].v[0] > 0.0);

    // Tangential friction exerted equal-sign torques r_c x F_t -> both spin in -z
    CHECK(S.pts[0].omega[2] < 0.0);
    CHECK_THAT(S.pts[0].omega[2], WithinRel(S.pts[1].omega[2], 1e-12));
}

TEST_CASE("pp DEM: soft-wall contact rebounds and spins a sliding grain",
          "[pp][dem]") {
    // Grain r = 1 mm at x = 0.0008 (overlapping x- wall at 0 by 0.2 mm),
    // moving into the wall (-x) while sliding along +y.
    const Tmp ppf("dsmc_pp_wall.txt",
        "1 0 0.0008 0.5 0.5  -1.0 2.0 0.0  2.0e-3 300 2500 800\n");
    const Tmp tbl("dsmc_cd_wall.tbl", "0 0\n1e6 0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    bc[0] = bc[1] = BoundaryKind::WallDiffuse;
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    auto c = base_cfg(ppf.path, tbl.path);
    c.dem = true;
    c.kn = 1.0e4; c.kt = 4.0e3;
    c.gn = 0.02;  c.gt = 0.01;
    c.mu = 0.5;
    S.init(c, unit_grid(), dims, bc, make_cart(), surf, meshes, n2_table());

    std::vector<int> cells = S.needed_cells();
    std::vector<pp::GasCellMoments> st(cells.size(), pp::GasCellMoments{});
    for (int step = 0; step < 30; ++step)
        S.couple(1e-5, cells, st);

    CHECK(S.pts[0].v[0] > 0.0);            // rebounded off x- wall
    CHECK(S.pts[0].v[1] < 2.0);            // tangential slip slowed by wall friction
    CHECK(S.pts[0].omega[2] > 0.0);        // r_c = (-r,0,0), F_t = (0,-|ft|,0) -> +z torque
}

TEST_CASE("pp dump_h5: writes HDF5 + XDMF datasets matching particle state",
          "[pp][hdf5]") {
    const Tmp ppf("dsmc_pp_h5.txt",
        "2 1 0.6 0.5 0.4  10 20 30  2.0e-4 350 2500 800\n"
        "1 0 0.2 0.3 0.1  -5  0  5  1.0e-4 300 1800 900\n");
    const Tmp tbl("dsmc_cd_h5.tbl", "0 0\n1e6 0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    S.init(base_cfg(ppf.path, tbl.path), unit_grid(), dims, bc,
           make_cart(), surf, meshes, n2_table());

    const std::string prefix = "/tmp/dsmc_pp_dump_test";
    S.dump_h5(prefix, 42, 4.2e-4);

    const std::string h5path   = "/tmp/dsmc_pp_dump_test_000042.h5";
    const std::string xdmfpath = "/tmp/dsmc_pp_dump_test_000042.xdmf";

    hid_t f = H5Fopen(h5path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(f >= 0);

    std::int64_t ids[2]{};
    double coords[6]{}, temp[2]{}, diam[2]{};
    hid_t d_id = H5Dopen2(f, "id", H5P_DEFAULT);
    hid_t d_x  = H5Dopen2(f, "coords", H5P_DEFAULT);
    hid_t d_t  = H5Dopen2(f, "temperature", H5P_DEFAULT);
    hid_t d_d  = H5Dopen2(f, "diameter", H5P_DEFAULT);
    REQUIRE(d_id >= 0); REQUIRE(d_x >= 0); REQUIRE(d_t >= 0); REQUIRE(d_d >= 0);
    H5Dread(d_id, H5T_NATIVE_INT64,  H5S_ALL, H5S_ALL, H5P_DEFAULT, ids);
    H5Dread(d_x,  H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, coords);
    H5Dread(d_t,  H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, temp);
    H5Dread(d_d,  H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, diam);
    H5Dclose(d_id); H5Dclose(d_x); H5Dclose(d_t); H5Dclose(d_d);
    H5Fclose(f);

    // Records are sorted by id: id 1 first, id 2 second
    CHECK(ids[0] == 1);
    CHECK(ids[1] == 2);
    CHECK_THAT(coords[0], WithinAbs(0.2, 1e-12));
    CHECK_THAT(coords[3], WithinAbs(0.6, 1e-12));
    CHECK_THAT(temp[0],   WithinAbs(300.0, 1e-12));
    CHECK_THAT(temp[1],   WithinAbs(350.0, 1e-12));
    CHECK_THAT(diam[0],   WithinAbs(1.0e-4, 1e-16));
    CHECK_THAT(diam[1],   WithinAbs(2.0e-4, 1e-16));

    std::ifstream xmf(xdmfpath);
    REQUIRE(xmf.good());

    std::remove(h5path.c_str());
    std::remove(xdmfpath.c_str());
}

TEST_CASE("pp DEM + migrate: CSR bin rebuild preserves tangential history and single-rank migrate compacts in-place",
          "[pp][dem]") {
    // Two colliding grains + one grain flying out of an outflow boundary:
    // verifies that (1) single-rank migrate() compacts dead particles in-place
    // without MPI, and (2) subsequent DEM neighbor-list rebuilds via the flat
    // CSR bins and linear sorted merge preserve momentum conservation.
    const Tmp ppf("dsmc_pp_csr.txt",
        "1 0 0.4991 0.5 0.5   1.0  1.0 0.0  2.0e-3 300 2500 800\n"
        "2 0 0.5009 0.5 0.5  -1.0 -1.0 0.0  2.0e-3 300 2500 800\n"
        "3 0 0.9990 0.2 0.2  500.0 0.0 0.0  2.0e-3 300 2500 800\n");
    const Tmp tbl("dsmc_cd_csr.tbl", "0 0\n1e6 0\n");
    pp::PointParticleSystem S;
    std::array<int,3> dims{1,1,1};
    std::array<BoundaryKind,6> bc; bc.fill(BoundaryKind::Periodic);
    bc[1] = BoundaryKind::Outlet;               // x+ is outflow -> grain 3 exits
    bc[0] = BoundaryKind::WallDiffuse;
    SurfTable surf{}; std::vector<surf::TriangulatedSurface> meshes;
    auto c = base_cfg(ppf.path, tbl.path);
    c.dem = true;
    c.kn = 5.0e3; c.kt = 2.0e3;
    c.gn = 0.05;  c.gt = 0.02;
    c.mu = 0.4;
    S.init(c, unit_grid(), dims, bc, make_cart(), surf, meshes, n2_table());
    REQUIRE(S.nactive == 3);

    for (int step = 0; step < 30; ++step) {
        std::vector<int> cells = S.needed_cells();
        std::vector<pp::GasCellMoments> st(cells.size(), pp::GasCellMoments{});
        S.couple(1e-5, cells, st);
        S.migrate();
    }

    // Grain 3 exited and was compacted out; grains 1 & 2 rebounded cleanly
    REQUIRE(S.nactive == 2);
    REQUIRE(S.pts.size() == 2);
    const double px = S.pts[0].mass * S.pts[0].v[0] + S.pts[1].mass * S.pts[1].v[0];
    const double py = S.pts[0].mass * S.pts[0].v[1] + S.pts[1].mass * S.pts[1].v[1];
    CHECK_THAT(px, WithinAbs(0.0, 1e-15));
    CHECK_THAT(py, WithinAbs(0.0, 1e-15));
    CHECK(S.pts[0].v[0] < 0.0);
    CHECK(S.pts[1].v[0] > 0.0);
}


