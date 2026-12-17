#include <hdf5.h>
#include <yaml-cpp/yaml.h>
#include <spawn.h>
#include <sys/wait.h>
#include <format>
#include <map>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "axisymmetric/context.hpp"
#include "cluster/output.hpp"
#include "gas/collision.hpp"
#include <cmath>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <unistd.h>

using namespace dsmc;
namespace {
using Ops = DeviceOps<collision::VssLb>;
using Catch::Matchers::WithinRel;
using cluster::download;

Grid cylinder(int nx, int ny, double h) {
    Grid g{};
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
    Grid g;
    Config cfg;
    Arena arena;
    axis::Context rings;
    cluster::Workspace ws;
    DeviceScratch sc{};
    BCParams bc{};
    Particle *p, *alt;
    int n = 0;
    double fn = 1;
    Box(Grid grid, int cap, bool clusters = true)
        : g(grid),
          arena(cluster::Workspace::fixed(cap, g.n_cells) +
                (cluster::Workspace::per_slot() + 2 * sizeof(Particle) + 10 * sizeof(int)) * cap +
                (cluster::Workspace::per_cell() + sizeof(CellAccum) + 2 * sizeof(int)) * g.n_cells +
                axis::Buffers::storage(g.n_cells, g.n_global[1]) +
                axis::Buffers::scan_storage(cap) +
                Ops::cub_temp_bytes(cap, g.n_cells, DeviceScratch{}, 0) + 65536) {
        cfg.axisymmetric = true;
        cfg.cluster.on = clusters;
        cfg.cluster.tiered = true;
        cfg.cluster.nucleation = false; // elastic, noncondensing equilibrium
        cfg.gas.sp[0] = preset::Ar;
        cfg.gas.sp[0].mass = cfg.gas.mass_avg = cfg.cluster.m1;
        cfg.gas.cdf[0] = 1.;
        cfg.bc_kind.fill(BCKind::WallSpecular);
        bc.T.fill(300);
        cfg.n0 = 3.e22;
        cfg.dt = .25 * g.dx[1] / sqrt(kBoltzmann * cfg.t0 / cfg.cluster.m1);
        cfg.seed = 72341;
        if (clusters) ws.allocate(arena, cfg.cluster, cap, g.n_cells, 0);
        else ws.allocate_transport(arena, cap);
        rings.buf.allocate(arena, cap, g.n_cells, g.n_global[1]);
        p = arena.carve<Particle>(cap);
        alt = arena.carve<Particle>(cap);
        sc.cell_id = arena.carve<int>(cap);
        sc.cell_id_s = arena.carve<int>(cap);
        sc.perm = arena.carve<int>(cap);
        sc.perm_s = arena.carve<int>(cap);
        sc.send_idx = arena.carve<int>(6 * cap);
        sc.cell_cnt = arena.carve<int>(g.n_cells);
        sc.cell_off = arena.carve<int>(g.n_cells + 1);
        sc.accum = arena.carve<CellAccum>(g.n_cells);
        sc.cub_temp_bytes = Ops::cub_temp_bytes(cap, g.n_cells, sc, 0);
        sc.cub_temp = arena.carve_bytes(sc.cub_temp_bytes);
    }

    void init(int ppc, bool weighted, unsigned seed) {
        cfg.seed = seed;
        cfg.radial_weight = weighted;
        fn = cfg.n0 * axis::reference_volume(g, weighted) / ppc;
        n = rings.fill(cfg, g, fn, p, ws, seed, 0);
        rings.setup(cfg, g, fn, 0);
        REQUIRE(cudaMemset(sc.accum, 0, g.n_cells * sizeof(CellAccum)) == cudaSuccess);
        if (cfg.cluster.on) ws.reset(g.n_cells, 0);
        sort();
    }
    void sort() {
        Ops::sort_by_cell(p, alt, n, g, sc, 0, true);
        ws.gather(sc.perm_s, n, 0);
        std::swap(p, alt);
    }
    void move(int step, int fresh = 0) {
        n = axis::move(p, alt, ws, n, fresh, g, cfg.axis, bc, cfg.bc_kind, cfg.gas,
                       cfg.radial_weight, cfg.dt, cfg.seed, step, sc.send_idx, rings.buf, 0);
    }
    void run(int steps) {
        for (int it = 1; it <= steps; ++it) {
            move(it);
            sort();
            if (cfg.cluster.on) {
                ws.step(p, alt, sc.cell_off, sc.cell_cnt, g.n_cells, nullptr, 0, cfg.dt, cfg.seed,
                        it, 0, rings.buf.density);
                n = ws.size(sc.cell_off, g.n_cells, 0);
            } else {
                axis::collide(p, ws.cur, sc, g.n_cells, rings.buf.density, cfg.gas, true, cfg.dt,
                              cfg.seed, it, 0);
            }
            axis::sample(p, ws.cur, sc.cell_off, g.n_cells, cfg.gas, rings.buf.sum, true, 0);
        }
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
    std::vector<Particle> p(4);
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
            std::array<axis::Moments, ny> rows{};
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
    b.cfg.bc_kind[0] = b.cfg.bc_kind[1] = BCKind::Inlet;
    for (int f = 0; f < 2; ++f) {
        b.cfg.axis.port[f] = {.25, 1.5, 250, BCKind::WallSpecular};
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
    std::vector<Particle> p(3);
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

    b.cfg.axis.nozzle = {0, 1.75, 1, .5, 300, BCKind::WallSpecular};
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
    b.cfg.axis.port[0].wall = BCKind::WallDiffuse;
    b.cfg.dt = 1.e-5;
    b.n = 4096;
    p.assign(b.n, Particle{});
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
YAML::Node case4() {
    return YAML::LoadFile(
        (fs::path(__FILE__).parent_path().parent_path() / "examples/axisym_freejet_ar.yaml")
            .string());
}

// Drive the actual solver, including the parser, migration/sort pipeline,
// sampling windows, collective HDF5 writer and XDMF descriptor.
using Data = std::map<std::string, std::vector<double>>;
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
    auto base = std::format("jet_{:06d}", step);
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
    if (!spec["cluster"]) {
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
} // namespace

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
        return Config::load(path);
    };
    auto doc = case4();
    doc.remove("radial_weight");
    auto cfg = load(doc);
    REQUIRE(cfg);
    CHECK(cfg->radial_weight);
    CHECK(cfg->axis.port[0].wall == BCKind::WallDiffuse);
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
    std::vector<Particle> p(b.n);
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
