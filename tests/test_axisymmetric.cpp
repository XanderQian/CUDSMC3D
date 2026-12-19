#include <hdf5.h>
#include "jet_fixture.hpp"
#include <spawn.h>
#include <sys/wait.h>
#include "io/TextFormatting.hpp"
#include <map>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "axisymmetry/AxisymmetricDomain.hpp"
#include "condensation/ClusterDiagnostics.hpp"
#include "kinetics/BinaryCollisions.hpp"
#include <cmath>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <unistd.h>

using namespace dsmc;
namespace {
using Ops = GasDynamicsGpuSolver<collision::VssLb>;
using Catch::Matchers::WithinRel;
using cluster::download;

CartesianBlock cylinder(int nx, int ny, double h) {
    CartesianBlock g{};
    g.hi = g.ghi = {nx * h, ny * h, h};
    g.dx = {h, h, h};
    g.inv_dx = {1 / h, 1 / h, 1 / h};
    g.n_global = g.n_local = {nx, ny, 1};
    g.n_cells = nx * ny;
    g.phys_face.fill(1);
    return g;
}
template <class T> void put(T* device, const std::vector<T>& v) {
    REQUIRE(cudaMemcpy(device, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) ==
            cudaSuccess);
}

struct Box {
    CartesianBlock g;
    SimulationConfig cfg;
    DeviceMemoryPool arena;
    axis::AxisymmetricDomain rings;
    cluster::ClusterSimulationState ws;
    SimulationDeviceBuffers sc{};
    BoundaryParameters bc{};
    SimulationParticle *p, *alt;
    int n = 0;
    double fn = 1;
    Box(CartesianBlock grid, int cap, bool clusters = true, axis::AxisymmetricOptions geometry = {}, bool tiered = true)
        : g(grid), cfg{.axis = geometry, .lo = grid.glo, .cluster = {.on = clusters}},
          arena(cluster::ClusterSimulationState::fixed(cap, g.n_cells) +
                (cluster::ClusterSimulationState::per_slot() + 2 * sizeof(SimulationParticle) + 10 * sizeof(int)) * cap +
                (cluster::ClusterSimulationState::per_cell() + sizeof(CellSamplingAccumulator) + 2 * sizeof(int)) * g.n_cells +
                axis::AxisymmetricDomain::storage(g.n_cells, g.n_global[1], cfg) +
                axis::AxisymmetricBuffers::scan_storage(cap) +
                Ops::cub_temp_bytes(cap, g.n_cells, SimulationDeviceBuffers{}, 0) + 65536) {
        cfg.axisymmetric = true;
        cfg.cluster.tiered = tiered;
        cfg.cluster.nucleation = false; // elastic, noncondensing equilibrium
        cfg.gas.sp[0] = preset::Ar;
        cfg.gas.sp[0].mass = cfg.gas.mass_avg = cfg.cluster.m1;
        cfg.gas.cdf[0] = 1.;
        cfg.bc_kind.fill(BoundaryKind::WallSpecular);
        bc.T.fill(300);
        cfg.n0 = 3.e22;
        cfg.dt = .25 * g.dx[1] / sqrt(kBoltzmann * cfg.t0 / cfg.cluster.m1);
        cfg.seed = 72341;
        if (clusters) ws.allocate(arena, cfg.cluster, cap, g.n_cells, 0);
        else ws.allocate_transport(arena, cap);
        rings.allocate(arena, cap, g.n_cells, g.n_global[1], cfg);
        p = arena.allocate<SimulationParticle>(cap);
        alt = arena.allocate<SimulationParticle>(cap);
        sc.cell_id = arena.allocate<int>(cap);
        sc.cell_id_s = arena.allocate<int>(cap);
        sc.perm = arena.allocate<int>(cap);
        sc.perm_s = arena.allocate<int>(cap);
        sc.send_idx = arena.allocate<int>(6 * cap);
        sc.cell_cnt = arena.allocate<int>(g.n_cells);
        sc.cell_off = arena.allocate<int>(g.n_cells + 1);
        sc.accum = arena.allocate<CellSamplingAccumulator>(g.n_cells);
        sc.cub_temp_bytes = Ops::cub_temp_bytes(cap, g.n_cells, sc, 0);
        sc.cub_temp = arena.allocateBytes(sc.cub_temp_bytes);
    }

    void init(int ppc, bool weighted, unsigned seed) {
        cfg.seed = seed;
        cfg.radial_weight = weighted;
        fn = cfg.n0 * axis::reference_volume(g, weighted) / ppc;
        n = rings.fill(cfg, g, fn, p, ws, seed, 0);
        rings.setup(cfg, g, fn, 0);
        REQUIRE(cudaMemset(sc.accum, 0, g.n_cells * sizeof(CellSamplingAccumulator)) == cudaSuccess);
        if (cfg.cluster.on) ws.reset(g.n_cells, 0);
        sort();
    }
    void sort() {
        Ops::sort_by_cell(p, alt, n, g, sc, 0, true, false, rings.ids, rings.cells);
        ws.gather(sc.perm_s, n, 0);
        std::swap(p, alt);
    }
    void move(int step, int fresh = 0) {
        n = axis::move(p, alt, ws, n, fresh, g, cfg.axis, bc, cfg.bc_kind, cfg.gas,
                       cfg.radial_weight, cfg.dt, cfg.seed, step, sc.send_idx, rings.buf, 0);
    }
    void advance(int it) {
        int nc = rings.cells;
        int fresh = rings.emit(cfg, g, p, ws, n, cfg.seed, it, 0);
        n += fresh;
        move(it, fresh);
        sort();
        if (cfg.cluster.on) {
            ws.step(p, alt, sc.cell_off, sc.cell_cnt, nc, nullptr, 0, cfg.dt, cfg.seed,
                    it, 0, rings.buf.density);
            n = ws.size(sc.cell_off, nc, 0);
        } else {
            axis::collide(p, ws.cur, sc, nc, rings.buf.density, cfg.gas, true, cfg.dt,
                          cfg.seed, it, 0);
        }
        axis::sample(p, ws.cur, sc.cell_off, nc, cfg.gas, rings.buf.sum, true, 0);
    }
    void run(int steps) {
        for (int it = 1; it <= steps; ++it) advance(it);
    }
    std::array<double, 2> totals() {
        axis::sample(p, ws.cur, sc.cell_off, g.n_cells, cfg.gas, rings.buf.instant, false, 0);
        double h[7];
        rings.diagnose(g, cfg.gas, h, 0);
        if (cfg.cluster.on) {
            ws.measure(sc.cell_off, g.n_cells, false, 0);
            auto cells = download(ws.moments, g.n_cells, 0);
            double atoms = 0, energy = 0;
            for (int i = 0; i < g.n_cells; ++i) {
                atoms += rings.weights[i] * cells[i].atoms;
                energy += rings.weights[i] * cells[i].energy;
            }
            REQUIRE(atoms == h[0]);
            REQUIRE_THAT(energy / cfg.cluster.m1, WithinRel(h[4], 1.e-12));
        }
        return {h[0], h[4]};
    }
};
} // namespace

TEST_CASE("Axisymmetric meridian rotation, annuli and full-state cloning",
          "[axisymmetric][axisymmetric-smoke]") {
    Box b(cylinder(2, 4, 1.), 32);
    b.cfg.dt = 1;
    b.cfg.radial_weight = true;
    std::vector<SimulationParticle> p(4);
    std::vector<cluster::Velocity> v{{0, -3, 0}, {0, 0, 1}, {0, -.5, 0}, {0, 1, 0}};
    for (auto& q : p)
        q.x = {.5f, .5f, 0};
    p[0].x[1] = p[3].x[1] = 3.5f;
    p[1].x[1] = 1.25f;
    p[0].e_rot = 7.e-22f;
    b.n = 4;
    put(b.p, p);
    put(b.ws.cur.v, v);
    put<int>(b.ws.cur.csize, {16, 1, 1, 1});
    put<int>(b.ws.cur.ctier, {3, 0, 0, 0});
    put<double>(b.ws.cur.cwfac, {.01, 1, 1, 1});
    put<double>(b.ws.cur.ceint, {1.e-20, 0, 0, 0});
    b.move(1);
    REQUIRE(b.n == 10);
    auto q = download(b.p, b.n, 0);
    auto vel = download(b.ws.cur.v, b.n, 0);
    auto sizes = download(b.ws.cur.csize, b.n, 0);
    auto tiers = download(b.ws.cur.ctier, b.n, 0);
    auto weights = download(b.ws.cur.cwfac, b.n, 0);
    auto e = download(b.ws.cur.ceint, b.n, 0);
    for (int i = 0; i < 7; ++i) {
        CHECK(q[i].x[1] == .5f);
        CHECK(q[i].x[2] == 0);
        CHECK(q[i].e_rot == p[0].e_rot);
        CHECK(vel[i][1] == -3);
        CHECK(sizes[i] == 16);
        CHECK(tiers[i] == 3);
        CHECK(weights[i] == .01);
        CHECK(e[i] == 1.e-20);
    }
    CHECK_THAT(q[7].x[1], WithinRel(sqrt(2.5625), 1e-6));
    CHECK_THAT(vel[7][1], WithinRel(1 / sqrt(2.5625), 1e-14));
    CHECK_THAT(vel[7][2], WithinRel(1.25 / sqrt(2.5625), 1e-14));
    CHECK(q[8].x[1] == 0);
    CHECK(vel[8][1] == .5);
    CHECK(vel[9][1] == -1);
    b.cfg.dt = 1.e-4;
    b.init(4, true, 42);
    b.run(2);
    CHECK(b.n > 0);
}

TEST_CASE("Axisymmetric equilibrium cylinder with and without radial weighting",
          "[axisymmetric][gpu]") {
    constexpr int nx = 512, ny = 6, ppc = 128, steps = 72, seeds = 8;
    for (bool cluster : {false, true}) {
        Box b(cylinder(nx, ny, 1.e-5), nx * ny * ppc * 2, cluster);
        for (bool weighted : {false, true}) {
            CAPTURE(cluster, weighted);
            std::array<axis::AxisymmetricMoments, ny> rows{};
            double drift[2]{}, square[2]{}, worst = 0;
            for (unsigned seed = 0; seed < seeds; ++seed) {
                b.init(ppc, weighted, 701 + seed);
                auto before = b.totals();
                b.run(steps);
                auto after = b.totals();
                for (int k = 0; k < 2; ++k) {
                    double diff = after[k] / before[k] - 1;
                    drift[k] += diff;
                    square[k] += diff * diff;
                    worst = std::max(worst, std::abs(diff));
                }
                if (!weighted) {
                    CHECK(after[0] == before[0]);
                    CHECK(std::abs(after[1] / before[1] - 1) < 1.e-11);
                }
                auto m = download(b.rings.buf.sum, nx * ny, 0);
                for (int i = 0; i < nx * ny; ++i) {
                    auto& row = rows[i / nx];
                    row.n += m[i].n;
                    row.mv += m[i].mv;
                    row.mv2 += m[i].mv2;
                    row.mass += m[i].mass;
                }
            }
            double dn = 0, dt[3]{}, ur = 0;
            for (int j = 0; j < ny; ++j) {
                auto& m = rows[j];
                double ratio = m.n * b.rings.density[j * nx] / (steps * seeds * nx * b.cfg.n0);
                dn = std::max(dn, std::abs(ratio - 1));
                ur = std::max(ur, std::abs(m.mv[1] / m.mass));
                for (int d = 0; d < 3; ++d) {
                    double t = (m.mv2[d] - m.mv[d] * m.mv[d] / m.mass) / (m.n * kBoltzmann);
                    dt[d] = std::max(dt[d], std::abs(t / b.cfg.t0 - 1));
                }
            }
            std::printf("cylinder cluster=%d weighted=%d dn=%.6g dT=(%.6g %.6g %.6g) "
                        "|ur|=%.6g worst=%.6g",
                        cluster, weighted, dn, dt[0], dt[1], dt[2], ur, worst);
            for (int k = 0; k < 2; ++k) {
                double avg = drift[k] / seeds;
                double se = std::sqrt(std::max(0., square[k] / seeds - avg * avg) / (seeds - 1));
                std::printf(" %c=%+.6g SE=%.6g", k ? 'E' : 'N', avg, se);
                if (weighted) CHECK(std::abs(avg) < 4 * se);
            }
            std::puts("");
            CHECK(dn < .015);
            for (double t : dt)
                CHECK(t < .015);
            CHECK(ur < .005 * sqrt(kBoltzmann * b.cfg.t0 / b.cfg.cluster.m1));
        }
    }
}

TEST_CASE("Axisymmetric clipped emission and nozzle contacts",
          "[axisymmetric][axisymmetric-smoke]") {
    Box b(cylinder(2, 4, 1.), 8192);
    b.cfg.radial_weight = true;
    b.cfg.dt = 1.e-5;
    b.cfg.bc_kind[0] = b.cfg.bc_kind[1] = BoundaryKind::Inlet;
    for (int f = 0; f < 2; ++f) {
        b.cfg.axis.port[f] = {.25, 1.5, 250, BoundaryKind::WallSpecular};
        b.cfg.bc[f].n_in = 1.e20;
    }
    double phi = inlet_flux(1.e20, 300, b.cfg.cluster.m1, 0);
    double a = axis::area(.25, 1) / .125, d = axis::area(1, 1.5) / .375;
    double fn = 2 * phi * b.cfg.dt * (a + d) / 4096.5;
    b.rings.setup(b.cfg, b.g, fn, 0);
    CHECK_THAT(b.rings.buf.rate, WithinRel(4096.5, 1.e-13));
    b.n = b.rings.emit(b.cfg, b.g, b.p, b.ws, 0, 17, 1, 0);
    REQUIRE(b.n == 4096);
    auto q = download(b.p, b.n, 0);
    double sum = 0;
    int inner = 0, left = 0;
    bool valid = true;
    for (auto& p : q) {
        double r = p.x[1];
        valid &= r >= .25 && r <= 1.5 && p.x[2] == 0;
        valid &= p.x[0] == 0 ? p.v[0] > 0 : p.v[0] < 0;
        left += p.x[0] == 0;
        if (r < 1) {
            ++inner;
            sum += r * r;
        }
    }
    CHECK(valid);
    CHECK(left == 2048);
    CHECK(std::abs(inner - 4096 * a / (a + d)) < 2);
    CHECK(std::abs(sum / inner - .53125) < .015);
    b.move(1, b.n);
    REQUIRE(b.n > 0);

    // Through the aperture, on its solid complement, and through r=0.
    b.cfg.dt = 1.;
    b.cfg.radial_weight = false;
    std::vector<SimulationParticle> p(3);
    p[0].x = {.5, 1., 0};
    p[1].x = {.5, 2., 0};
    p[2].x = {.5, .125, 0};
    b.n = 3;
    put(b.p, p);
    put<cluster::Velocity>(b.ws.cur.v, {{-1, 0, 0}, {-1, 0, 0}, {0, -.5, 0}});
    b.move(2);
    REQUIRE(b.n == 2);
    q = download(b.p, b.n, 0);
    CHECK(q[0].x[0] == .5);
    CHECK(q[0].v[0] == 1);
    CHECK(q[1].x[1] == .375);
    CHECK(q[1].v[1] == .5);

    b.cfg.axis.nozzle = {0, 1.75, 1, .5, 300, BoundaryKind::WallSpecular};
    p[0].x = {.5, 1., 0};
    p[1].x = {1.875, 2.5, 0};
    put(b.p, p);
    put<cluster::Velocity>(b.ws.cur.v, {{0, 1, 0}, {-.25, 0, 0}});
    b.move(3);
    REQUIRE(b.n == 2);
    q = download(b.p, b.n, 0);
    CHECK_THAT(q[0].x[0], WithinRel(1.1, 1.e-6));
    CHECK_THAT(q[0].x[1], WithinRel(.8, 1.e-6));
    CHECK(q[1].v[0] == .25);
    double volume = 0;
    for (int c = 0; c < b.g.n_cells; ++c)
        volume += axis::volume(b.g, c, b.cfg.axis.nozzle);
    CHECK_THAT(volume, WithinRel(axis::pi * (1.75 * (1 + 1.875 + 1.875 * 1.875) / 3 + 4.), 1.e-13));

    // Diffuse orifice wall, mass 16 m1. Test normal flux and internal
    // accommodation independently of the translational contribution.
    b.cfg.axis.nozzle = {};
    b.cfg.axis.port[0].wall = BoundaryKind::WallDiffuse;
    b.cfg.dt = 1.e-5;
    b.n = 4096;
    p.assign(b.n, SimulationParticle{});
    for (auto& a : p)
        a.x = {.0001, 2., 0};
    put(b.p, p);
    put(b.ws.cur.v, std::vector<cluster::Velocity>(b.n, {-100., 0, 0}));
    put(b.ws.cur.csize, std::vector<int>(b.n, 16));
    b.move(4);
    REQUIRE(b.n == 4096);
    auto v = download(b.ws.cur.v, b.n, 0);
    auto e = download(b.ws.cur.ceint, b.n, 0);
    double vn2 = 0, ei = 0;
    for (int i = 0; i < b.n; ++i) {
        vn2 += v[i][0] * v[i][0];
        ei += e[i];
    }
    CHECK_THAT(vn2 * 16 * b.cfg.cluster.m1 / (2 * b.n * kBoltzmann), WithinRel(250., .05));
    CHECK_THAT(2 * ei / (cluster::zeta(16) * b.n * kBoltzmann), WithinRel(250., .015));
}

namespace {
namespace fs = std::filesystem;
struct RunDir {
    fs::path path = fs::temp_directory_path() / ("dsmc-axis-" + std::to_string(getpid()));
    RunDir() { REQUIRE(fs::create_directory(path)); }
    ~RunDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};
} // namespace
namespace jet_fixture {
YAML::Node case4() {
    return YAML::LoadFile(
        (fs::path(__FILE__).parent_path().parent_path() / "examples/axisym_freejet_ar.yaml")
            .string());
}

// Drive the actual solver, including the parser, migration/sort pipeline,
// sampling windows, collective HDF5 writer and XDMF descriptor.
Data run_jet(YAML::Node spec) {
    RunDir tmp;
    auto file = (tmp.path / "input.yaml").string();
    spec["run"]["output_prefix"] = (tmp.path / "jet").string();
    std::ofstream(file) << spec;
    std::string exe = DSMC_EXECUTABLE;
    char* args[]{exe.data(), file.data(), nullptr};
    auto start = std::chrono::steady_clock::now();
    pid_t child;
    REQUIRE(posix_spawn(&child, exe.data(), nullptr, nullptr, args, environ) == 0);
    int status;
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(status == 0);
    double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    auto step = spec["run"]["steps"].as<int>();
    auto base = fmt::format("jet_{:06d}", step);
    auto path = tmp.path / (base + ".h5");
    std::ifstream xml(tmp.path / (base + ".xdmf"));
    std::string text{std::istreambuf_iterator<char>(xml), {}};
    REQUIRE(text.contains("</Xdmf>"));
    hid_t h = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(h >= 0);
    H5G_info_t info{};
    REQUIRE(H5Gget_info(h, &info) == 0);
    Data data;
    for (hsize_t k = 0; k < info.nlinks; ++k) {
        char name[256];
        REQUIRE(H5Lget_name_by_idx(h, ".", H5_INDEX_NAME, H5_ITER_INC, k, name, sizeof(name),
                                   H5P_DEFAULT) > 0);
        CAPTURE(name);
        REQUIRE(text.contains(base + ".h5:" + name + "<"));
        hid_t ds = H5Dopen2(h, name, H5P_DEFAULT);
        REQUIRE(ds >= 0);
        hid_t space = H5Dget_space(ds);
        hsize_t dims[4]{};
        bool vector = std::string_view(name) == "velocity";
        REQUIRE(H5Sget_simple_extent_dims(space, dims, nullptr) == (vector ? 4 : 3));
        REQUIRE(dims[0] == 1);
        REQUIRE(dims[1] == spec["domain"]["cells"][1].as<int>());
        REQUIRE(dims[2] == spec["domain"]["cells"][0].as<int>());
        if (vector) REQUIRE(dims[3] == 3);
        auto& field = data[name];
        field.resize(H5Sget_simple_extent_npoints(space));
        REQUIRE(H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, field.data()) >= 0);
        REQUIRE(std::ranges::all_of(field, [](double v) { return std::isfinite(v); }));
        H5Sclose(space);
        H5Dclose(ds);
    }
    H5Fclose(h);
    double n = 0;
    if (!spec["cluster"] && spec["gas"]["fn"].as<double>() > 0) {
        for (size_t i = 0; i < data.at("number_density").size(); ++i)
            n += data.at("number_density")[i] * data.at("cell_volume")[i] /
                 data.at("radial_weight")[i];
        n /= spec["gas"]["fn"].as<double>();
        std::printf("steady mean simulators=%.7g ", n);
    }
    std::printf("solver %d steps %.3f s (%.4f ms/step including startup and I/O)\n", step, elapsed,
                1000 * elapsed / step);
    return data;
}
} // namespace jet_fixture
using jet_fixture::case4;
using jet_fixture::run_jet;

TEST_CASE("Axisymmetric Bykov Case 4 sonic plane and tiered cluster freezing",
          "[axisymmetric][jet]") {
    auto cfg = case4();
    auto data = run_jet(cfg);
    int nx = cfg["domain"]["cells"][0].as<int>(), ny = nx / 2;
    struct Region {
        double mon = 0, clusters = 0, atoms = 0, nuc = 0, tg = 0, tc = 0;
        double fraction() const { return clusters / (mon + clusters); }
    };
    auto region = [&](int lo, int hi) {
        Region s;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                double x = (i + .5) * 20 / nx, r = (j + .5) * 20 / nx;
                if (x < lo || x >= hi || r > std::max(.2, .1 * x)) continue;
                int c = i + j * nx;
                double vol = data.at("cell_volume")[c];
                double mon = data.at("n_mon")[c] * vol, cl = data.at("n_clu")[c] * vol;
                s.mon += mon;
                s.clusters += cl;
                s.atoms += data.at("n_atom")[c] * vol;
                s.tg += data.at("T_gas")[c] * mon;
                s.tc += data.at("T_clu")[c] * cl;
                s.nuc += data.at("rnuc")[c] * vol;
            }
        REQUIRE(s.mon > 0);
        REQUIRE(s.clusters > 0);
        s.tg /= s.mon;
        s.tc /= s.clusters;
        s.nuc /= s.mon;
        std::printf("Case 4 [%d,%d] Xclu=%.6g N=%.5g Tg=%.5g Tc=%.5g rnuc/nmon=%.5g/s\n", lo, hi,
                    s.fraction(), (s.atoms - s.mon) / s.clusters, s.tg, s.tc, s.nuc);
        return s;
    };
    auto near = region(0, 2), mid = region(8, 12), far = region(12, 16);
    CHECK(near.nuc > 0);
    CHECK(far.nuc < .01 * near.nuc);
    CHECK(far.fraction() > 1.e-4);
    CHECK(far.fraction() < .005);
    CHECK_THAT(far.fraction(), WithinRel(mid.fraction(), .25));
    CHECK_THAT((far.atoms - far.mon) / far.clusters, WithinRel(2., .05));
    CHECK(far.tc > far.tg);
    CHECK(mid.tc > mid.tg);
}

TEST_CASE("Axisymmetric configuration defaults and incompatible geometry", "[axisymmetric]") {
    RunDir tmp;
    auto path = (tmp.path / "config.yaml").string();
    auto load = [&](const YAML::Node& doc) {
        std::ofstream(path) << doc;
        return SimulationConfig::load(path);
    };
    auto doc = case4();
    doc.remove("radial_weight");
    auto cfg = load(doc);
    REQUIRE(cfg);
    CHECK(cfg->radial_weight);
    CHECK(cfg->axis.port[0].wall == BoundaryKind::WallDiffuse);
    CHECK_THAT(cfg->axis.port[0].hi, WithinRel(1.93e-4, 1.e-12));
    doc["domain"]["cells"][2] = 2;
    CHECK_FALSE(load(doc));
    doc = case4();
    doc["domain"]["lo"] = YAML::Load("[0,0.001,0]");
    CHECK_FALSE(load(doc));
    doc = case4();
    doc["boundaries"]["y-"]["type"] = "diffuse";
    CHECK_FALSE(load(doc));
    doc = case4();
    doc["boundaries"]["x-"]["inlet_r_min"] = 1.;
    CHECK_FALSE(load(doc));
    doc = case4();
    doc["boundaries"]["x-"]["outside"] = "outlet";
    CHECK_FALSE(load(doc));
    doc = case4();
    doc["amr"] = YAML::Load("{max_level: 2}");
    CHECK_FALSE(load(doc));
    doc = case4();
    doc["nozzle"] = YAML::Load("{x_end: 0.001, r_in: 0.0002, r_out: 0.0005, wall: specular}");
    REQUIRE(load(doc));
    cfg = load(YAML::Load("domain: {hi: [1,1,1]}\nradial_weight: true"));
    REQUIRE(cfg);
    CHECK_FALSE(cfg->axisymmetric);
    CHECK_FALSE(cfg->radial_weight);
}

TEST_CASE("Axisymmetric radial roulette, fractional clones and NTC subcells",
          "[axisymmetric][axisymmetric-smoke]") {
    Box b(cylinder(1, 4, 1.), 16384, false);
    b.cfg.radial_weight = true;
    b.cfg.dt = 1.;
    b.n = 8192;
    std::vector<SimulationParticle> p(b.n);
    std::vector<cluster::Velocity> v(b.n);
    for (int i = 0; i < b.n; ++i) {
        bool inward = i < 4096;
        p[i].x = {.5f, inward ? 3.5f : 1.5f, 0};
        v[i] = {0, inward ? -2. : 2., 0};
    }
    put(b.p, p);
    b.ws.init(b.p, 0, b.n, 0);
    put(b.ws.cur.v, v);
    b.move(1);
    auto q = download(b.p, b.n, 0);
    int clones = std::ranges::count_if(q, [](auto& a) { return a.x[1] < 2; });
    CHECK_THAT(clones / 4096., WithinRel(7. / 3, .02));
    CHECK_THAT((b.n - clones) / 4096., WithinRel(3. / 7, .06));

    b.cfg.dt = 1.e-4;
    b.cfg.n0 = 1.e19;
    b.init(256, false, 712);
    auto before = b.totals();
    Ops::sort_by_cell(b.p, b.alt, b.n, b.g, b.sc, 0, true, true);
    b.ws.gather(b.sc.perm_s, b.n, 0);
    std::swap(b.p, b.alt);
    axis::collide(b.p, b.ws.cur, b.sc, 4, b.rings.buf.density, b.cfg.gas, false, b.cfg.dt,
                  b.cfg.seed, 1, 0, true);
    auto after = b.totals();
    CHECK(std::abs(after[1] / before[1] - 1) < 1.e-11);
    CHECK(download(b.sc.accum, 4, 0)[3].ncoll > 0);
}

namespace {
// For an axisymmetric scalar the first radial derivative vanishes on
// the axis. Estimate its value there by fitting a + b (r/x)^2 in each
// individual x slice. The fit sees no reference data.
struct OnAxis {
    double w = 0, r2 = 0, r4 = 0, y = 0, yr2 = 0;
    void add(double s, double weight, double value) {
        w += weight;
        r2 += weight * s;
        r4 += weight * s * s;
        y += weight * value;
        yr2 += weight * value * s;
    }
    double value() const {
        double det = w * r4 - r2 * r2;
        REQUIRE(det > 0);
        return (r4 * y - r2 * yr2) / det;
    }
};

struct Probe {
    double density = 0, reference_n = 0, mach = 0, reference_m = 0;
    int slices = 0;
    void add(double x, double n, double ux, double temperature) {
        // Ashkenas & Sherman, gamma = 5/3. Average the reference over
        // precisely the same axial stations as the sampled field.
        double a = 3.26 * std::pow(x - .075, 2. / 3);
        double m = a - 2 / a;
        reference_n += std::pow(1 + m * m / 3, -1.5);
        reference_m += m;
        REQUIRE(n > 0);
        REQUIRE(temperature > 0);
        density += n;
        mach += ux / std::sqrt((5. / 3) * kBoltzmann * temperature / 6.6335e-26);
        ++slices;
    }
    double dn() const { return density / reference_n - 1; }
    double dm() const { return mach / reference_m - 1; }
};
using Profile = std::array<Probe, 13>;
Profile ashkenas_sherman(bool weighted) {
    auto spec = case4();
    spec.remove("cluster");
    spec["radial_weight"] = weighted;
    constexpr double d = 386.e-6;
    constexpr double n0 = 133000. / (295. * kBoltzmann);
    constexpr double nstar = n0 * .75 * std::sqrt(.75);
    constexpr int resolution = 40;
    int nx = 20 * resolution, ny = 10 * resolution;
    double h = d / resolution;
    spec["domain"]["cells"][0] = nx;
    spec["domain"]["cells"][1] = ny;
    spec["domain"]["hi"][2] = h;
    spec["gas"]["n0"] = n0;
    spec["gas"]["fn"] = nstar * (weighted ? 2 * axis::pi * 10 * d * h * h : axis::pi * h * h * h) /
                        (weighted ? 540 : 40);
    spec["boundaries"]["x-"]["n_in"] = nstar;
    spec["run"]["collision_subcells"] = true;
    spec["run"]["dt"] = 6.e-10;
    spec["run"]["steps"] = 55732;
    spec["run"]["output_every"] = 27866;
    spec["run"]["diag_every"] = 27866;
    spec["run"]["max_particles"] = weighted ? 1200000 : 7200000;
    auto data = run_jet(spec);
    auto& n = data.at("number_density");
    auto& t = data.at("temperature_tr");
    auto& v = data.at("velocity");
    auto& volume = data.at("cell_volume");
    Profile profile{}, narrow{}, first{};
    // The fit extends to one orifice radius at the first station (x=3d)
    // and the same angle downstream. Also report bandwidth sensitivity
    // and raw first-ring values, especially noisy in the dilute tail.
    for (int i = 0; i < nx; ++i) {
        double x = (i + .5) / resolution;
        int k = int(x + .5) - 3;
        if (k < 0 || k >= int(profile.size())) continue;
        auto on_axis = [&](Probe& station, double slope) {
            OnAxis number, axial, temp;
            for (int j = 0; j < ny && (j + .5) / resolution < slope * x; ++j) {
                int c = i + j * nx;
                // Area mean of (r/x)^2 in this annulus.
                double s = (j * j + j + .5) / ((i + .5) * (i + .5));
                number.add(s, volume[c], n[c] / n0);
                axial.add(s, volume[c] * n[c], v[3 * c]);
                temp.add(s, volume[c] * n[c], t[c]);
            }
            station.add(x, number.value(), axial.value(), temp.value());
        };
        on_axis(profile[k], 1. / 6);
        on_axis(narrow[k], 1. / 12);
        first[k].add(x, n[i] / n0, v[3 * i], t[i]);
    }
    for (int k = 0; k < 13; ++k) {
        const auto& p = profile[k];
        std::printf("AS weighted=%d x/d=%d n/n0=%.7g M=%.6g dn=%+.6g dM=%+.6g "
                    "half-width dn=%+.6g dM=%+.6g first ring dn=%+.6g dM=%+.6g\n",
                    weighted, k + 3, p.density / p.slices, p.mach / p.slices, p.dn(), p.dm(),
                    narrow[k].dn(), narrow[k].dm(), first[k].dn(), first[k].dm());
        CAPTURE(weighted, k);
        REQUIRE(p.slices == resolution);
        CHECK(std::abs(p.dn()) < .05);
        CHECK(std::abs(p.dm()) < .05);
    }
    return profile;
}
} // namespace

TEST_CASE("Axisymmetric sonic Ar jet against Ashkenas-Sherman", "[axisymmetric][jet]") {
    auto weighted = ashkenas_sherman(true);
    auto uniform = ashkenas_sherman(false);
    for (int k = 0; k < 13; ++k) {
        CAPTURE(k);
        CHECK(std::abs((1 + weighted[k].dn()) / (1 + uniform[k].dn()) - 1) < .05);
        CHECK(std::abs((1 + weighted[k].dm()) / (1 + uniform[k].dm()) - 1) < .05);
    }
}

namespace {
axis::AxisymmetricOptions plate(double start, double end, double h, double r0 = 0, double r1 = 0) {
    axis::AxisymmetricOptions opt;
    opt.nozzle = {start, end, r0, (r1 - r0) / (end - start), 300, BoundaryKind::WallSpecular};
    opt.port[0].stagnation = h > 0;
    opt.port[0].hi = h;
    return opt;
}

void stagnation(Box& b) {
    b.cfg.ic = "reservoir";
    b.cfg.bc_kind[0] = BoundaryKind::Inlet;
    b.cfg.bc[0].n_in = b.cfg.n0;
    b.cfg.bc[0].T = b.cfg.t0;
}

YAML::Node reservoir_case() {
    return YAML::LoadFile(
        (fs::path(__FILE__).parent_path().parent_path() / "examples/bykov_case4_reservoir.yaml")
            .string());
}
} // namespace

TEST_CASE("Axisymmetric reservoir configuration and exact clipped frusta",
          "[axisymmetric][axisymmetric-smoke][reservoir]") {
    RunDir tmp;
    auto file = (tmp.path / "plate.yaml").string();
    auto load = [&](YAML::Node doc) {
        std::ofstream(file) << doc;
        return SimulationConfig::load(file);
    };
    auto doc = reservoir_case();
    auto cfg = load(doc);
    REQUIRE(cfg);
    CHECK(cfg->axis.reservoir_h() == .000579);
    CHECK(cfg->bc_kind[0] == BoundaryKind::Inlet);
    CHECK(cfg->bc[0].n_in == cfg->n0);
    CHECK(cfg->bc[0].T == cfg->t0);
    CHECK(cfg->bc[0].vel.normSquared() == 0);
    doc["nozzle"]["r_in"] = 0;
    doc["nozzle"]["r_out"] = 0;
    REQUIRE(load(doc));
    doc.remove("reservoir");
    CHECK_FALSE(load(doc));
    doc["gas"]["ic"] = "vacuum";
    doc["nozzle"]["r_in"] = .000193;
    doc["nozzle"]["r_out"] = .0004;
    cfg = load(doc);
    REQUIRE(cfg);
    CHECK(cfg->axis.port[0].hi == cfg->hi[1]);
    doc["nozzle"].remove("x_start");
    cfg = load(doc);
    REQUIRE(cfg);
    CHECK(cfg->axis.nozzle.start == cfg->lo[0]);
    CHECK(cfg->axis.port[0].hi == .000193);
    for (double x : {-.001, 0., .00001}) {
        doc["nozzle"]["x_start"] = x;
        CHECK_FALSE(load(doc));
    }
    for (double h : {0., .00015, .006}) {
        doc = reservoir_case();
        doc["reservoir"]["h"] = h;
        CHECK_FALSE(load(doc));
    }
    doc = reservoir_case();
    doc.remove("nozzle");
    CHECK_FALSE(load(doc));
    doc = reservoir_case();
    doc["boundaries"]["x-"] = YAML::Load("{type: inlet, vel: [200,0,0]}");
    CHECK_FALSE(load(doc));

    // Both planes and both cone orientations cut cells. The upstream
    // cell in ring 2 is also cut radially by the cylindrical port.
    auto g = cylinder(5, 4, 1.);
    for (double r : {.5, 2.}) {
        auto opt = plate(1.25, 3.75, 2.5, r, 2.5 - r);
        double vol = 0;
        for (int c = 0; c < g.n_cells; ++c)
            vol += axis::volume(g, c, opt.nozzle, 2.5);
        double exact = axis::pi * (1.25 * (2.5 * 2.5 + 16) + 2.5 * (4 + 1 + .25) / 3);
        CHECK_THAT(vol, WithinRel(exact, 1.e-13));
        CHECK_THAT(axis::volume(g, 11, opt.nozzle, 2.5),
                   WithinRel(.25 * axis::area(2, 2.5), 1.e-13));
        CHECK_THAT(axis::volume(g, 13, opt.nozzle, 2.5), WithinRel(.25 * axis::area(2, 3), 1.e-13));
        CHECK(axis::volume(g, 12, opt.nozzle, 2.5) == 0);
        Box b(g, 4096, false, opt);
        b.init(160, false, 21);
        REQUIRE(b.n == std::round(b.cfg.n0 * exact / b.fn));
        auto initial = download(b.p, b.n, 0);
        CHECK(std::ranges::all_of(initial, [&](const auto& q) {
            double x = q.x[0];
            return !q.flag && q.x[1] < (x < 1.25 ? 2.5 : x > 3.75 ? 4. : opt.nozzle.at(x));
        }));
    }
    auto thin = plate(1.25, 1.75, 0, 1, 1);
    CHECK_THAT(axis::volume(g, 11, thin.nozzle), WithinRel(.5 * axis::area(2, 3), 1.e-13));
}

TEST_CASE("Axisymmetric interior plate three-face 3D flight and cylindrical escape",
          "[axisymmetric][axisymmetric-smoke][reservoir]") {
    Box b(cylinder(6, 4, 1.), 32, true, plate(2, 4, 2.5, 1, 1));
    b.cfg.dt = 1;
    auto shoot = [&](std::vector<cluster::Velocity> x, std::vector<cluster::Velocity> v) {
        b.n = int(x.size());
        std::vector<SimulationParticle> p(b.n);
        for (int i = 0; i < b.n; ++i)
            p[i].x = {float(x[i][0]), float(x[i][1]), 0};
        put(b.p, p);
        b.ws.init(b.p, 0, b.n, 0);
        put(b.ws.cur.v, v);
        b.move(1);
        return download(b.p, b.n, 0);
    };
    // Azimuthal motion alone moves the first two rays outside the aperture
    // at contact. It also hits the bore and crosses the reservoir cylinder.
    auto q =
        shoot({{1.5, .8}, {4.5, .8}, {3, .6}, {1.5, .25}, {1, 2}, {5, 2}, {3, .5}},
              {{1, 0, 1.5}, {-1, 0, 1.5}, {0, 0, 1.6}, {3, 0, 0}, {0, 0, 2}, {0, 0, 2}, {0, 8, 0}});
    REQUIRE(q.size() == 6);
    CHECK(q[0].x[0] == 1.5);
    CHECK(q[0].v[0] == -1);
    CHECK(q[1].x[0] == 4.5);
    CHECK(q[1].v[0] == 1);
    CHECK_THAT(q[2].x[1], WithinRel(.6, 1.e-6));
    CHECK_THAT(q[2].v[2], WithinRel(1.6, 1.e-6));
    CHECK(q[3].x[0] == 4.5);
    CHECK_THAT(q[4].x[1], WithinRel(std::sqrt(8.), 1.e-6));
    CHECK(q[5].x[1] == .5f);
    CHECK(q[5].v[1] == 8);

    // Enter either aperture and strike the cone on the same leg.
    b.cfg.axis = plate(2, 4, 0, 1, 2);
    q = shoot({{1.5, .375}, {4.5, 1.5}}, {{2, 1.5, 0}, {-2, 0, 0}});
    REQUIRE(q.size() == 2);
    CHECK_THAT(q[0].x[0], WithinRel(3.6, 1.e-6));
    CHECK_THAT(q[0].x[1], WithinRel(1.675, 1.e-6));
    CHECK_THAT(q[1].x[0], WithinRel(2.7, 1.e-6));
    CHECK_THAT(q[1].x[1], WithinRel(1.1, 1.e-6));

    // A skew ray meets the cone at t=.5, x=3, y=.9, z=1.2, r=1.5.
    // At impact vr=1.92 and vtheta=1.44. The radial impulse creates vx.
    b.cfg.dt = .75;
    q = shoot({{3, .9}}, {{0, 0, 2.4}});
    REQUIRE(q.size() == 1);
    CHECK_THAT(q[0].v[0], WithinRel(1.536, 1.e-6));
    CHECK_THAT(q[0].x[0], WithinRel(3.384, 1.e-6));
    CHECK_THAT(q[0].x[1], WithinRel(std::hypot(1.5 - .25 * 1.152, .25 * 1.44), 1.e-6));
    CHECK_THAT(q[0].x[1] * q[0].v[2], WithinRel(.9 * 2.4, 1.e-6));
}

TEST_CASE("Axisymmetric diffuse plate accommodates whole clusters on every face",
          "[axisymmetric][axisymmetric-smoke][reservoir]") {
    constexpr int count = 4096;
    Box b(cylinder(6, 4, 1.), count * 3, true, plate(2, 4, 2.5, 1, 1));
    b.cfg.dt = 1.e-5;
    b.cfg.axis.nozzle.wall = BoundaryKind::WallDiffuse;
    b.cfg.axis.nozzle.T = 295;
    b.n = 3 * count;
    std::vector<SimulationParticle> p(b.n);
    std::vector<cluster::Velocity> v(b.n);
    for (int i = 0; i < count; ++i) {
        p[i].x = {1.9999f, 2, 0};
        p[count + i].x = {3, .9999f, 0};
        p[2 * count + i].x = {4.0001f, 2, 0};
        v[i][0] = v[count + i][1] = 100;
        v[2 * count + i][0] = -100;
    }
    put(b.p, p);
    b.ws.init(b.p, 0, b.n, 0);
    put(b.ws.cur.v, v);
    put(b.ws.cur.csize, std::vector<int>(b.n, 16));
    b.move(17);
    REQUIRE(b.n == 3 * count);
    v = download(b.ws.cur.v, b.n, 0);
    auto energy = download(b.ws.cur.ceint, b.n, 0);
    for (int face = 0; face < 3; ++face) {
        CAPTURE(face);
        double vn2 = 0, ei = 0;
        int inward = 0;
        for (int i = face * count; i < (face + 1) * count; ++i) {
            double vn = face == 1 ? -v[i][1] : (face == 0 ? -v[i][0] : v[i][0]);
            inward += vn > 0;
            vn2 += vn * vn;
            ei += energy[i];
        }
        CHECK(inward == count);
        CHECK_THAT(vn2 * 16 * b.cfg.cluster.m1 / (2 * count * kBoltzmann), WithinRel(295., .05));
        CHECK_THAT(2 * ei / (cluster::zeta(16) * count * kBoltzmann), WithinRel(295., .015));
    }
}

TEST_CASE("Axisymmetric stagnant ports have the Hertz-Knudsen flux and velocity moments",
          "[axisymmetric][axisymmetric-smoke][reservoir]") {
    for (bool weighted : {false, true}) {
        CAPTURE(weighted);
        constexpr double h = 2, length = 3.25;
        Box b(cylinder(6, 5, 1.), 40000, false, plate(length, 4.5, h));
        stagnation(b);
        b.cfg.dt = 1.e-6;
        b.cfg.radial_weight = weighted;
        double sigma = std::sqrt(kBoltzmann * b.cfg.t0 / b.cfg.gas.mass_avg);
        double flux = b.cfg.n0 * sigma / std::sqrt(2 * axis::pi);
        double side = 2 * axis::pi * h * length / axis::weight(b.g, 1, weighted);
        double front = axis::area(0, 1) / axis::weight(b.g, 0, weighted) +
                       axis::area(1, 2) / axis::weight(b.g, 1, weighted);
        double fn = flux * b.cfg.dt * (side + front) / 32768.25;
        b.rings.setup(b.cfg, b.g, fn, 0);
        CHECK_THAT(b.rings.buf.rate, WithinRel(32768.25, 1.e-13));
        b.n = b.rings.emit(b.cfg, b.g, b.p, b.ws, 0, 417, 1, 0);
        REQUIRE(b.n == 32768);
        auto particles = download(b.p, b.n, 0);
        struct Stats {
            int n = 0;
            double pos = 0, vn = 0, vn2 = 0, vt = 0, vt2 = 0, az = 0, az2 = 0;
        } stat[2];
        bool valid = true;
        for (const auto& p : particles) {
            bool cyl = p.x[0] != 0;
            valid &= cyl ? p.x[1] == h && p.x[0] > 0 && p.x[0] < length : p.x[1] < h;
            double vn = (cyl ? -p.v[1] : p.v[0]) / sigma;
            double vt = (cyl ? p.v[0] : p.v[1]) / sigma, az = p.v[2] / sigma;
            valid &= vn > 0 && !p.flag && p.x[2] == 0;
            auto& s = stat[cyl];
            ++s.n;
            double r = p.x[1], j = std::floor(r);
            s.pos += cyl ? p.x[0] / length : (r * r - j * j) / (2 * j + 1);
            s.vn += vn;
            s.vn2 += vn * vn;
            s.vt += vt;
            s.vt2 += vt * vt;
            s.az += az;
            s.az2 += az * az;
        }
        CHECK(valid);
        CHECK(std::abs(stat[1].n - b.n * side / (side + front)) < 1);
        for (auto& s : stat) {
            CHECK(std::abs(s.pos / s.n - .5) < .012);
            CHECK_THAT(s.vn / s.n, WithinRel(std::sqrt(axis::pi / 2), .025));
            CHECK_THAT(s.vn2 / s.n, WithinRel(2., .04));
            CHECK(std::abs(s.vt / s.n) < .04);
            CHECK(std::abs(s.az / s.n) < .04);
            CHECK_THAT(s.vt2 / s.n, WithinRel(1., .05));
            CHECK_THAT(s.az2 / s.n, WithinRel(1., .05));
        }
        b.move(1, b.n);
        auto moved = download(b.p, b.n, 0);
        CHECK(std::ranges::all_of(
            moved, [](const auto& q) { return q.x[0] >= 0 && q.x[0] < length && q.x[1] < h; }));

        // An interior MPI slab cuts the cylinder but owns neither axial face.
        b.g.phys_face[0] = b.g.phys_face[1] = 0;
        b.g.lo[0] = 2;
        b.g.hi[0] = 4;
        b.g.i0[0] = b.g.n_local[0] = 2;
        b.g.n_cells = 10;
        b.rings.setup(b.cfg, b.g, fn, 0);
        CHECK_THAT(b.rings.buf.rate,
                   WithinRel(flux * b.cfg.dt * side / fn * 1.25 / length, 1.e-13));
        REQUIRE(b.rings.buf.rows == 1);
        CHECK(b.rings.cells == 4);
    }
}

TEST_CASE("Axisymmetric compact reservoir fill and sealed particle confinement",
          "[axisymmetric][axisymmetric-smoke][reservoir]") {
    constexpr double dx = 1.e-5, h = 2.75 * dx, end = 3.75 * dx;
    for (bool tiered : {true, false})
        for (bool weighted : {true, false}) {
            CAPTURE(tiered, weighted);
            auto opt = plate(end, 5 * dx, h);
            opt.nozzle.wall = BoundaryKind::WallDiffuse;
            Box b(cylinder(7, 5, dx), 8192, true, opt, tiered);
            stagnation(b);
            b.cfg.v0 = {2000, 0, 0}; // stagnant IC must ignore a bulk drift
            b.init(256, weighted, 521);
            REQUIRE(b.rings.cells == 22); // 12 reservoir cells + 10 in vacuum
            double expected = 0;
            for (int j = 0; j < 3; ++j) {
                double hi = std::min(h, (j + 1) * dx);
                expected += b.cfg.n0 * end * axis::area(j * dx, hi) /
                            (b.fn * axis::weight(b.g, j, weighted));
            }
            CHECK(b.n == std::round(expected));
            for (int step = 0; step <= 8; ++step) {
                if (step) b.advance(step);
                REQUIRE(b.n > 0);
                auto particles = download(b.p, b.n, 0);
                double u = 0;
                int leaks = 0;
                for (const auto& p : particles) {
                    leaks += p.flag || p.x[0] < 0 || p.x[0] >= end || p.x[1] >= h;
                    u += p.v[0];
                }
                CHECK(leaks == 0);
                CHECK(std::abs(u / b.n) < 40);
            }
            // A dimer and trimer share bin 1 but only one contributes to X2.
            put<int>(b.ws.cur.csize, {2, 3});
            put<double>(b.ws.cur.cwfac, {.1, .1});
            b.ws.measure(b.sc.cell_off, b.rings.cells, true, 0, b.rings.dimers);
            auto dimers = download(b.rings.dimers, b.rings.cells, 0);
            CHECK_THAT(std::accumulate(dimers.begin(), dimers.end(), 0.), WithinRel(.1, 1.e-14));
        }
}

TEST_CASE("Axisymmetric sealed stagnant reservoir equilibrium throughout every open cell",
          "[axisymmetric][reservoir][gpu]") {
    constexpr int nx = 7, nr = 5;
    constexpr double dx = 1.e-5, n0 = 1.e22, t0 = 295;
    for (bool weighted : {true, false}) {
        CAPTURE(weighted);
        auto spec = reservoir_case();
        spec.remove("cluster");
        spec["radial_weight"] = weighted;
        spec["domain"] = YAML::Load("{hi: [7.e-5, 5.e-5, 1.e-5], cells: [7,5,1]}");
        spec["gas"]["n0"] = n0;
        spec["reservoir"]["h"] = 2.75 * dx;
        spec["nozzle"]["x_start"] = 3.75 * dx;
        spec["nozzle"]["x_end"] = 5 * dx;
        spec["nozzle"]["r_in"] = 0.;
        spec["nozzle"]["r_out"] = 0.;
        auto run = spec["run"];
        run["ppc"] = 3072;
        run["max_particles"] = 65536;
        run["dt"] = .6 * dx / std::sqrt(kBoltzmann * t0 / 6.6335e-26);
        run["steps"] = 2000;
        run["sample_every"] = 1;
        run["output_every"] = 1000;
        run["diag_every"] = 1000;
        auto data = run_jet(spec);
        int leaks = 0, checked = 0;
        double dn = 0, dt[3]{}, speed = 0;
        constexpr const char* temp[] = {"T_x", "T_r", "T_theta"};
        for (int c = 0; c < nx * nr; ++c) {
            double n = data.at("number_density")[c];
            if (c % nx >= 4 || c / nx >= 3) {
                leaks += n != 0;
                continue;
            }
            ++checked;
            dn = std::max(dn, std::abs(n / n0 - 1));
            for (int d = 0; d < 3; ++d) {
                dt[d] = std::max(dt[d], std::abs(data.at(temp[d])[c] / t0 - 1));
                speed = std::max(speed, std::abs(data.at("velocity")[3 * c + d]));
            }
        }
        std::printf("Sealed reservoir weighted=%d cells=%d max dn=%.8g dT=(%.8g %.8g %.8g) "
                    "max |u_i|=%.6g m/s leaking cells=%d\n",
                    weighted, checked, dn, dt[0], dt[1], dt[2], speed, leaks);
        CHECK(checked == 12);
        CHECK(leaks == 0);
        CHECK(dn < .015);
        for (double error : dt)
            CHECK(error < .015);
        CHECK(speed < .015 * std::sqrt(kBoltzmann * t0 / 6.6335e-26));
    }
}

TEST_CASE("Axisymmetric Bykov Case 4 full reservoir acceleration and dimer freezing",
          "[axisymmetric][reservoir][jet]") {
    // Keep all physical dimensions, chemistry and the 50-100 us window of
    // the A100 example. Reduce spatial/particle resolution for the V100.
    auto spec = reservoir_case();
    constexpr int nx = 990, nr = 240;
    spec["domain"]["cells"][0] = nx;
    spec["domain"]["cells"][1] = nr;
    auto run = spec["run"];
    run["ppc"] = 256;
    run["max_particles"] = 600000;
    run["dt"] = 1.e-9;
    run["steps"] = 100000;
    run["output_every"] = 50000;
    auto data = run_jet(spec);

    constexpr double R = 193.e-6, d = 2 * R, length = 3.5 * R, h = 3 * R, H = 50.e-6;
    constexpr double xmin = -length - H, dx = (120 * R - xmin) / nx, dr = 30 * R / nr;
    const auto& vol = data.at("cell_volume");
    const auto& n = data.at("number_density");
    const auto& n2 = data.at("n_dimer");
    const auto& mon = data.at("n_mon");
    const auto& clu = data.at("n_clu");
    const auto& gas = data.at("T_gas");
    const auto& temp = data.at("T_clu");
    const auto& rate = data.at("rnuc");
    const auto& v = data.at("velocity");
    double exact = axis::pi * (length * h * h + H * R * R + 120 * R * (30 * R) * (30 * R));
    CHECK_THAT(std::accumulate(vol.begin(), vol.end(), 0.), WithinRel(exact, 1.e-11));
    int leaks = 0, invalid = 0;
    for (int c = 0; c < nx * nr; ++c) {
        leaks += !vol[c] && n[c] != 0;
        invalid += n2[c] < 0 || n2[c] > clu[c] * (1 + 1.e-10);
    }
    CHECK(leaks == 0);
    CHECK(invalid == 0);

    // Integrate extensive counts using the physical ring volumes. For x=0
    // interpolate the two bracketing cell centres before taking the ratio.
    struct Region {
        double total = 0, dimers = 0, monomers = 0, clusters = 0;
        double ux = 0, tg = 0, tc = 0, nuc = 0;
        double x2() const { return dimers / total; }
        double mach() const { return ux / std::sqrt((5. / 3) * kBoltzmann * tg / 6.6335e-26); }
    };
    auto region = [&](double lo, double hi, double angle = .1) {
        Region s;
        for (int i = 0; i < nx; ++i) {
            double x = xmin + (i + .5) * dx;
            double w =
                lo == hi ? std::max(0., 1 - std::abs(x) / dx) : double(x >= lo * d && x < hi * d);
            if (!w) continue;
            for (int j = 0; j < nr && (j + .5) * dr < std::max(.2 * d, angle * x); ++j) {
                int c = j * nx + i;
                double dw = vol[c] * w;
                s.total += dw * n[c];
                s.dimers += dw * n2[c];
                s.monomers += dw * mon[c];
                s.clusters += dw * clu[c];
                s.ux += dw * mon[c] * v[3 * c];
                s.tg += dw * mon[c] * gas[c];
                s.tc += dw * clu[c] * temp[c];
                s.nuc += dw * rate[c];
            }
        }
        REQUIRE(s.monomers > 0);
        REQUIRE(s.clusters > 0);
        s.ux /= s.monomers;
        s.tg /= s.monomers;
        s.tc /= s.clusters;
        s.nuc /= s.monomers;
        std::printf("Bykov x/d=[%g,%g] angle=%g X2=%.12g U=%.6g M=%.6g "
                    "Tgas=%.6g Tclu=%.6g rnuc/nmon=%.6g/s\n",
                    lo, hi, angle, s.x2(), s.ux, s.mach(), s.tg, s.tc, s.nuc);
        return s;
    };
    double previous = 0, a = xmin / d;
    for (double b : {-1.4, -1., -.6, -.3, -H / d}) {
        auto upstream = region(a, b);
        CHECK(upstream.ux > previous);
        CHECK(upstream.mach() < 1.);
        previous = upstream.ux;
        a = b;
    }
    auto exit = region(0, 0);
    CHECK(exit.x2() > 0);
    CHECK(exit.ux > previous);
    CHECK_THAT(exit.mach(), WithinRel(1., .2));
    auto near = region(0, 2), mid = region(24, 40), far = region(40, 56);
    CHECK(near.nuc > 0);
    CHECK(mid.nuc < .01 * near.nuc);
    CHECK(far.nuc < .01 * near.nuc);
    CHECK_THAT(far.x2(), WithinRel(mid.x2(), .3));
    CHECK(mid.tc > 2 * mid.tg);
    CHECK(far.tc > 2 * far.tg);
    CHECK(far.x2() > exit.x2());
    // Published Fig. 7(b) / 12(a) value is approximate. Report the actual
    // deviation and cone-width sensitivity separately from the plateau test.
    constexpr double reference = 1.e-3;
    std::printf("Bykov terminal X2=%.12g reference~%.3g difference=%+.4f%%\n", far.x2(), reference,
                100 * (far.x2() / reference - 1));
    CHECK(far.x2() > .25 * reference);
    CHECK(far.x2() < 4 * reference);
    region(40, 56, .05);
    region(40, 56, .15);
}
