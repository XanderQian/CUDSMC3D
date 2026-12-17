// Independent 0-D periodic boxes share one launch. In a homogeneous cell
// free flight is the identity on the collision state. Transport, real wall
// flight and wire-format permutations are exercised separately.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include "cluster/device.cuh"
#include "device/device_ops.cuh"
#include "gas/collision.hpp"

using namespace dsmc;
using namespace dsmc::cluster;
namespace {
void ck(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
template <class T> std::vector<T> read(const T* device, int n) {
    std::vector<T> host(n);
    ck(cudaMemcpy(host.data(), device, sizeof(T) * n, cudaMemcpyDeviceToHost));
    return host;
}
template <class T> void put(T* device, const std::vector<T>& host) {
    ck(cudaMemcpy(device, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice));
}

struct Boxes {
    int cells, ppc, cap;
    double density, dt;
    unsigned seed;
    int step = 0;
    Arena arena;
    Workspace ws;
    Particle *p, *alt;
    int *off, *count;
    // Seed sizes replace the first entries in each box.
    Boxes(Model m, int nc, int np, double rho, double t, double timestep, unsigned key,
          const std::vector<int>& sizes = {}, double tc = 0, int extra = 2)
        : cells(nc), ppc(np), cap(nc * np * extra), density(rho), dt(timestep), seed(key),
          arena(Workspace::fixed(cap, nc) + (Workspace::per_slot() + 2 * sizeof(Particle)) * cap +
                (Workspace::per_cell() + 2 * sizeof(int)) * nc + 8192) {
        ws.allocate(arena, m, cap, nc, nullptr);
        p = arena.carve<Particle>(cap);
        alt = arena.carve<Particle>(cap);
        off = arena.carve<int>(nc + 1);
        count = arena.carve<int>(nc);
        std::vector<int> offsets(nc + 1), n(nc * np), tier(nc * np);
        std::vector<double> e(nc * np), w(nc * np);
        std::vector<Velocity> v(nc * np);
        std::vector<Particle> particles(nc * np);
        std::mt19937_64 rng(key);
        std::normal_distribution<double> normal;
        std::uniform_real_distribution<float> u;
        for (int i = 0; i < nc * np; ++i) {
            int k = i % np;
            n[i] = k < int(sizes.size()) ? sizes[k] : 1;
            tier[i] = bin(n[i]);
            w[i] = m.weight(tier[i]);
            double sigma = sqrt(kBoltzmann * t / (n[i] * m.m1));
            for (int d = 0; d < 3; ++d) {
                v[i][d] = sigma * normal(rng);
                particles[i].v[d] = v[i][d];
                particles[i].x[d] = u(rng);
            }
            if (n[i] > 1)
                e[i] = std::gamma_distribution<double>(.5 * zeta(n[i]))(rng) * kBoltzmann * tc;
        }
        for (int i = 0; i <= nc; ++i) offsets[i] = i * np;
        put(off, offsets);
        put(p, particles);
        put(ws.cur.v, v);
        put(ws.cur.ceint, e);
        put(ws.cur.cwfac, w);
        put(ws.cur.ctier, tier);
        put(ws.cur.csize, n);
    }
    int size() const { return ws.size(off, cells, nullptr); }
    void run(int steps, bool fly = false) {
        Grid box{};
        box.hi = box.ghi = {1.e-6, 1.e-6, 1.e-6};
        box.wrap_face.fill(1);
        for (int it = 0; it < steps; ++it) {
            if (fly) ws.move_box(p, size(), box, {}, {}, dt, seed, step, nullptr);
            ws.step(p, alt, off, count, cells, nullptr, density / ppc, dt, seed, ++step, nullptr);
        }
        int alive = size();
        REQUIRE(alive > 0);
    }
    std::vector<Moments> moments() {
        ws.measure(off, cells, false, nullptr);
        return read(ws.moments, cells);
    }
    Counters counters() {
        Counters x{};
        for (auto& a : read(ws.stats, cells)) {
            x.attempts += a.attempts;
            x.collisions += a.collisions;
            x.nuc += a.nuc;
            x.stick += a.stick;
            x.diss += a.diss;
            x.evap += a.evap;
            x.coal += a.coal;
            x.heat += a.heat;
            x.clones += a.clones;
            x.kept += a.kept;
            x.killed += a.killed;
            x.clips += a.clips;
            x.peak = std::max(x.peak, a.peak);
        }
        return x;
    }
};
} // namespace
TEST_CASE("Cluster binding, bins, cutoff and kinetic rates", "[cluster]") {
    Model m;
    using Catch::Matchers::WithinRel;
    for (int b = 0; b < bins; ++b) {
        CHECK(bin(lower(b)) == b);
        if (b) CHECK(bin(lower(b) - 1) == b - 1);
    }
    CHECK(m.bind(2) == 121 * kBoltzmann);
    CHECK_THAT(m.release(4, 6) / m.bind(10),
               WithinRel(1 - (m.bind(4) + m.bind(6)) / m.bind(10), 1e-12));
    CHECK_THAT(m.keq(80) * 1e28, WithinRel(1.4711577087999, 1e-12));
    CHECK_THAT(m.kd(80) / m.kr(80) * m.keq(80), WithinRel(1., 1e-13));
    CHECK(m.diss_shape(m.D2()) == 0.);
    // Independent integration over bound internal energy y and colliding
    // relative energy z in kT units, before the convolution in diss_scale.
    // z = x-y+u^2 resolves the square root at the dissociation threshold.
    for (double t : {40., 60., 80., 100., 150., 200., 300.}) {
        const double x = m.D2_K / t;
        constexpr int n = 256;
        auto weight = [](int i) { return (i == 0 || i == n) ? 1 : (i % 2 ? 4 : 2); };
        double integral = 0;
        for (int i = 0; i <= n; ++i) {
            const double y = x * i / n;
            for (int j = 1; j <= n; ++j) {
                const double u = 8. * j / n, z = x - y + u * u;
                integral += weight(i) * weight(j) * y * z * std::exp(-y - z) * 2 * u *
                            m.diss_shape((y + z) * kBoltzmann * t);
            }
        }
        const double avg = integral * (8. * x / (9. * n * n)) / (1 - (1 + x) * std::exp(-x));
        const double index = std::log2(t) * 64, k = std::floor(index);
        const double scale = std::lerp(diss_scale(m, std::exp2(k / 64)),
                                       diss_scale(m, std::exp2((k + 1) / 64)), index - k);
        CHECK_THAT(m.mean21(t) * scale * avg / m.kd(t), WithinRel(1., 1e-5));
    }
    m.tiered = true;
    CHECK(m.target(13, 3) == 3);
    CHECK(m.target(12, 3) == 2);
    CHECK(m.target(16, 2) == 3);
    CHECK(m.target(1, 1) == 0);
    m.kr_b = -2;
    Rates r(m);
    CHECK(r.P_dim_raw(m, m.D2(), 1e25, cutoff_rate(m, 80)) > 0);
    CHECK(r.P_dim_raw(m, 2 * m.D2(), 1e25, cutoff_rate(m, 80)) == 0);
}

TEST_CASE("Cluster 1A uniform isolated conservation", "[cluster][1a]") {
    Model m;
    m.Ps0 = .8;
    Boxes b(m, 32, 192, 5e24, 40, 1e-10, 12345, {2, 2, 2, 5, 5, 5, 10, 20}, 100);
    auto initial = b.moments();
    auto x0 = read(b.p, b.size());
    for (auto& q : x0) q.x *= 1.e-6f;
    put(b.p, x0);
    b.run(10000, true);
    bool wrapped = true;
    for (auto& q : read(b.p, b.size()))
        for (int d = 0; d < 3; ++d) wrapped &= q.x[d] >= 0 && q.x[d] < 1.e-6f;
    REQUIRE(wrapped);
    auto final = b.moments();
    double dp = 0, de = 0;
    for (int i = 0; i < b.cells; ++i) {
        CHECK(initial[i].atoms == final[i].atoms);
        dp = std::max(dp, sqrt((final[i].momentum - initial[i].momentum).norm2() /
                               initial[i].momentum.norm2()));
        de = std::max(de, std::abs((final[i].energy - initial[i].energy) / initial[i].energy));
    }
    auto x = b.counters();
    std::printf("1A dp=%.5g de=%.5g nuc=%ld stick=%ld diss=%ld heat=%ld evap=%ld coal=%ld\n", dp,
                de, x.nuc, x.stick, x.diss, x.heat, x.evap, x.coal);
    CHECK(dp < 1e-11);
    CHECK(de < 1e-11);
    CHECK(x.nuc > 0);
    CHECK(x.stick > 0);
    CHECK(x.diss > 0);
    CHECK(x.evap > 0);
    CHECK(x.heat > 0);
    CHECK(x.coal > 0);
}

TEST_CASE("Cluster 2B+ thermal and density scans", "[cluster][2b]") {
    Model m;
    m.sticking = m.coalescence = false;
    m.max_size = 2;
    double sweep[3]{};
    int k = 0;
    for (auto [t, rho] : std::vector<std::pair<double, double>>{{40, 5e24},
                                                                {60, 1e25},
                                                                {80, 2e24},
                                                                {80, 6.32e24},
                                                                {80, 2e25},
                                                                {100, 3e25},
                                                                {150, 5e25},
                                                                {200, 8e25},
                                                                {300, 1.5e26}}) {
        Boxes b(m, 1024, 384, rho, t, .1 / (rho * m.mean11(t)), 100 + int(t + rho / 1e24));
        b.run(200);
        int samples = t == 80 ? 360 : 120;
        for (int j = 0; j < samples; ++j) {
            b.run(6);
            b.ws.measure(b.off, b.cells, true, nullptr);
        }
        double dim = 0, mon = 0, v2 = 0;
        for (auto& sample : read(b.ws.samples, b.cells)) {
            auto& s = sample.sums;
            dim += s.clusters;
            mon += s.mon;
            v2 += s.mono_v2;
        }
        double keq = dim * b.cells * samples * b.ppc / (mon * mon * rho);
        double tg = m.m1 * v2 / (3 * mon * kBoltzmann);
        auto x = b.counters();
        std::printf("2B+ %.0f K rho=%.3g Tgas=%.3f K_eq=%.6g ratio=%.5f clips=%ld peak=%.4g\n", t,
                    rho, tg, keq, keq / m.keq(t), x.clips, x.peak);
        std::fflush(stdout);
        CHECK(std::abs(keq / m.keq(t) - 1) < (t == 80 ? .05 : .15));
        if (t == 80) sweep[k++] = keq;
    }
    double mean = (sweep[0] + sweep[1] + sweep[2]) / 3;
    for (auto x : sweep) CHECK(std::abs(x / mean - 1) < .05);
}

TEST_CASE("Cluster 2A two temperature relaxation", "[cluster][2a]") {
    Model m;
    m.nucleation = m.sticking = m.evaporation = m.dimer_dissoc = m.coalescence = false;
    // Increase the frequency of the same LB operator to speed relaxation.
    m.Zc = 1.;
    std::vector<int> sizes;
    for (int n : {2, 10, 100, 1000}) sizes.insert(sizes.end(), 4, n);
    Boxes b(m, 512, 256, 5e24, 50, 1e-10, 23456, sizes, 200);
    double energy = 0, dof = 0;
    for (auto& z : b.moments()) {
        energy += .5 * m.m1 * (z.all_v2 - z.momentum.norm2() / z.atoms) + z.internal;
        dof += 3 * (b.ppc - 1) + z.dof;
    }
    double teq = 2 * energy / (kBoltzmann * dof);
    b.run(1800);
    double t[4]{}, tg = 0;
    constexpr int samples = 24;
    for (int j = 0; j < samples; ++j) {
        b.run(20);
        auto e = read(b.ws.cur.ceint, b.size());
        for (int c = 0; c < b.cells; ++c)
            for (int k = 0; k < 16; ++k) t[k / 4] += e[c * b.ppc + k];
        for (auto& s : b.moments())
            tg += m.m1 * (s.mono_v2 - s.mono_v.norm2() / s.mon) / (3 * kBoltzmann * (s.mon - 1));
    }
    tg /= samples * b.cells;
    std::printf("2A Teq=%.4f Tgas=%.4f\n", teq, tg);
    CHECK(std::abs(tg / teq - 1) < .02);
    for (int k = 0; k < 4; ++k) {
        int n = sizes[4 * k];
        t[k] /= samples * b.cells * 4 * .5 * kBoltzmann * zeta(n);
        std::printf("2A n=%d T=%.4f ratio=%.6f\n", n, t[k], t[k] / teq);
        CHECK(std::abs(t[k] / teq - 1) < .02);
    }
}

TEST_CASE("Cluster 1B tiered ensemble conservation", "[cluster][1b]") {
    Model m;
    m.tiered = true;
    Boxes b(m, 1024, 192, 5e24, 40, 1e-10, 4012, {2, 2, 5, 5, 5, 20, 20, 20}, 100, 4);
    auto initial = b.moments();
    b.run(1200);
    auto final = b.moments();
    auto x = b.counters();
    std::printf("1B M=%d clone=%ld keep=%ld kill=%ld\n", b.cells, x.clones, x.kept, x.killed);
    CHECK(x.clones > 0);
    CHECK(x.killed > 0);
    CHECK(x.kept > 0);
    for (int k = 0; k < 5; ++k) {
        auto get = [k](const Moments& z) {
            return k == 0 ? z.atoms : k == 4 ? z.energy : z.momentum[k - 1];
        };
        double sum = 0, sum2 = 0;
        for (int i = 0; i < b.cells; ++i) {
            double diff = get(final[i]) - get(initial[i]);
            sum += diff;
            sum2 += diff * diff;
        }
        double mean = sum / b.cells;
        double se = sqrt((sum2 / b.cells - mean * mean) / (b.cells - 1));
        std::printf("1B k=%d mean=%.5g SE=%.5g z=%.4g\n", k, mean, se, mean / se);
        CHECK(std::abs(mean) <= 3 * se);
    }
}

TEST_CASE("Cluster 2C growth from pure monomers", "[cluster][2c]") {
    struct Growth {
        double atoms = 0, bound = 0, clusters = 0;
        double fraction() const { return bound / atoms; }
        double mean() const { return bound / clusters; }
        void add(const Moments& z) {
            atoms += z.atoms;
            bound += z.atoms - z.mon;
            clusters += z.clusters;
        }
    };
    struct Curve {
        Growth window[6], instant[6];
    };
    // Match the SPARTA growth benchmark's cell population. Use identical
    // initial Maxwell samples and run sequentially to limit device memory.
    auto run = [](Model m) {
        Boxes box(m, 256, 40000, 1e24, 25, 5e-10, 5001);
        Curve result{};
        for (int k = 0; k < 6; ++k) {
            box.run(1800);
            // A 100 ns window ending at each microsecond and its endpoint.
            for (int j = 0; j < 20; ++j) {
                box.run(10);
                for (auto& z : box.moments()) {
                    result.window[k].add(z);
                    if (j == 19) result.instant[k].add(z);
                }
            }
            const auto& v = result.instant[k];
            std::printf("2C tiered=%d step=%d g=%.8g mean=%.8g clusters=%.8g\n",
                        m.tiered, box.step, v.fraction(), v.mean(), v.clusters);
            std::fflush(stdout);
        }
        auto stats = box.counters();
        std::printf("2C tiered=%d dimer_weight=%g clips=%ld peak=%.4g clones=%ld\n",
                    m.tiered, m.weight(1), stats.clips, stats.peak, stats.clones);
        if (m.tiered) CHECK(stats.clones > 0);
        std::fflush(stdout);
        return result;
    };
    auto compare = [](const char* label, const Growth* a, const Growth* b) {
        for (int i = 0; i < 6; ++i) {
            double ga = a[i].fraction(), gb = b[i].fraction();
            double na = a[i].mean(), nb = b[i].mean();
            std::printf("2C %s step=%d g=%.6g,%.6g N=%.6g,%.6g ratios=%.5f,%.5f\n", label,
                        2000 * (i + 1), ga, gb, na, nb, gb / ga, nb / na);
            CHECK(std::abs(gb / ga - 1) < .03);
            CHECK(std::abs(nb / na - 1) < .03);
        }
        std::fflush(stdout);
    };
    Model m;
    auto uniform = run(m);
    m.tiered = true;
    // Unit weight through trimers avoids boosting the low-energy
    // formation tail. Clone from N=4, then again at N=16 and N=256.
    m.tier_weights[1] = 1;
    for (int k = 2; k < bins; ++k) m.tier_weights[k] = k < 3 ? .5 : k < 5 ? .25 : .125;
    auto tiered = run(m);
    compare("instant", uniform.instant, tiered.instant);
    compare("window", uniform.window, tiered.window);
}

TEST_CASE("Cluster GPU mixed cell smoke", "[cluster][cluster-smoke]") {
    Model m;
    m.tiered = true;
    m.Ps0 = .6;
    Boxes b(m, 9, 256, 5e24, 40, 6e-10, 5113, {2, 2, 2, 5, 5, 20, 20, 20}, 130, 6);
    b.run(12);
    auto z = b.moments();
    for (auto& s : z) CHECK(std::isfinite(s.energy));
    CHECK(b.counters().collisions > 0);
}

TEST_CASE("Cluster diffuse box reaches wall temperature", "[cluster][wall-cluster]") {
    constexpr int np = 24576;
    constexpr double tw = 150.;
    Model m;
    m.alpha_int = .8;
    std::vector<int> sizes;
    for (int n : {1, 10, 100, 1000}) sizes.insert(sizes.end(), np, n);
    Boxes b(m, 1, 4 * np, 1e24, 40, .18 / sqrt(kBoltzmann * tw / m.m1), 13642, sizes, 40);
    Grid g{};
    g.hi = g.ghi = {1, 1, 1};
    g.phys_face.fill(1);
    BCParams bc;
    bc.T.fill(tw);
    std::array<BCKind, 6> wall;
    wall.fill(BCKind::WallDiffuse);
    double tr[4]{}, internal[4]{};
    int samples = 0;
    for (int step = 1; step <= 1800; ++step) {
        b.ws.move_box(b.p, 4 * np, g, bc, wall, b.dt, b.seed, step, nullptr);
        if (step <= 1200 || step % 60) continue;
        ++samples;
        auto v = read(b.ws.cur.v, 4 * np);
        auto e = read(b.ws.cur.ceint, 4 * np);
        for (int j = 0; j < 4 * np; ++j) {
            tr[j / np] += v[j].norm2() * sizes[j] * m.m1 / (3 * kBoltzmann);
            if (sizes[j] > 1) internal[j / np] += 2 * e[j] / (kBoltzmann * zeta(sizes[j]));
        }
    }
    for (int k = 0; k < 4; ++k) {
        tr[k] /= np * samples;
        internal[k] /= np * samples;
        std::printf("wall N=%d Ttr=%.5g Tint=%.5g\n", sizes[k * np], tr[k], internal[k]);
        CHECK(std::abs(tr[k] / tw - 1) < .02);
        if (k)
            CHECK(std::abs(internal[k] / tw - 1) < .02);
        else
            CHECK(internal[k] == 0.);
    }
}

TEST_CASE("Cluster wire, permutation, compact and accommodation", "[cluster][cluster-smoke]") {
    Model m;
    m.tiered = true;
    m.alpha_int = 0;
    Boxes b(m, 1, 5, 1e24, 80, 1e-3, 112, {1, 10, 100, 1000, 2}, 60);
    auto& ws = b.ws;
    auto v = read(ws.cur.v, 5);
    auto e = read(ws.cur.ceint, 5);
    auto a = read(b.p, 5);
    for (auto& q : a) q.flag = flag_sent(0, 0);
    put(b.p, a);
    Grid g{};
    g.hi = g.ghi = {1, 1, 1};
    g.wrap_face.fill(1);
    put(ws.list, std::vector{3, 4, 2, 1, 0});
    auto wire = reinterpret_cast<Particle*>(ws.product);
    ws.pack(b.p, ws.list, wire, 5, g, 0, 0, nullptr);
    ws.append(b.p, 0, wire, 5, nullptr);
    // One deleted entry and one subsequent sorted permutation.
    a = read(b.p, 5);
    for (const auto& q : a) REQUIRE(q.flag == 0);
    a[1].flag = flag_dead();
    put(b.p, a);
    REQUIRE(ws.compact(b.p, b.alt, 5, ws.list, ws.list + 5, nullptr) == 4);
    put(ws.list, std::vector{1, 0, 3, 2});
    ws.gather(ws.list, 4, nullptr);
    auto n = read(ws.cur.csize, 4);
    REQUIRE(n == std::vector<int>{100, 1000, 1, 10});
    auto w = read(ws.cur.cwfac, 4);
    auto t = read(ws.cur.ctier, 4);
    auto u = read(ws.cur.v, 4);
    auto energy = read(ws.cur.ceint, 4);
    for (int k = 0; k < 4; ++k) {
        int i = k ^ 2;
        CHECK(energy[k] == e[i]);
        CHECK((u[k] - v[i]).norm2() == 0.);
        CHECK(t[k] == bin(n[k]));
        CHECK(w[k] == m.weight(t[k]));
    }
    g.wrap_face.fill(0);
    g.phys_face.fill(1);
    BCParams walls;
    walls.T.fill(300);
    for (int k = 0; k < 4; ++k) {
        a[k].flag = 0;
        a[k].x = {.5f, .5f, .5f};
        a[k].x[0] = u[k][0] > 0 ? .999999f : .000001f;
    }
    put(b.p, a);
    ws.move_box(b.p, 4, g, walls, {}, 1e-4, 324, 11, nullptr);
    CHECK(read(ws.cur.ceint, 4) == energy);
    CHECK((read(ws.cur.v, 4)[1] - u[1]).norm2() > 0);
}

TEST_CASE("Cluster V100 collision throughput", "[cluster][cluster-bench]") {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0));
    for (int np : {64, 1024}) {
        Model m;
        int nc = 1048576 / np;
        Boxes b(m, nc, np, 5.e24, 40, 1.e-10, 6123, {2, 5, 10}, 40);
        b.run(20);
        auto a = b.counters();
        auto start = std::chrono::steady_clock::now();
        b.run(300);
        double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        auto z = b.counters();
        auto attempts = z.attempts - a.attempts, accepted = z.collisions - a.collisions;
        std::printf("bench %s cells=%d ppc=%d sec=%.6f attempts=%ld collisions=%ld attempts/s=%.6g "
                    "collisions/s=%.6g\n",
                    prop.name, nc, np, sec, attempts, accepted, attempts / sec, accepted / sec);
        CHECK(attempts >= accepted);
        CHECK(accepted > 0);
    }
}

TEST_CASE("Cluster competitive dissociation and saturation", "[cluster][cluster-smoke]") {
    Model m;
    m.heat_transfer = false;
    m.nucleation = false;
    m.evaporation = false;
    // No LB trials and unit sticking. Dissociation must still compete.
    Boxes hot(m, 64, 128, 2.e25, 200, 1e-10, 171, std::vector<int>(8, 2), 10);
    hot.run(5);
    auto stats = hot.counters();
    CHECK(stats.diss > 0);
    CHECK(stats.stick > 0);
    CHECK(stats.heat == 0);

    m.nucleation = true;
    m.tiered = true;
    m.max_size = 2;
    m.dimer_dissoc = false;
    m.kr_a *= 1.e5;
    Boxes cold(m, 16, 64, 1e24, 40, 5e-10, 1222);
    cold.run(1);
    stats = cold.counters();
    CHECK(stats.peak > 1);
    CHECK(stats.clips > 0);
    CHECK(stats.nuc > 0);
    auto n = read(cold.ws.cur.csize, cold.size());
    auto e = read(cold.ws.cur.ceint, cold.size());
    bool bound = true;
    for (int i = 0; i < int(n.size()); ++i)
        bound &= n[i] == 1 ? e[i] == 0 : n[i] == 2 && e[i] >= 0 && e[i] < m.D2();
    CHECK(bound);
}

TEST_CASE("Cluster single-particle RRK cascade and capacity guard", "[cluster][cluster-smoke]") {
    Model m;
    Boxes b(m, 1, 1, 1.e24, 40, 1.e-8, 73, {20}, 5000, 32);
    auto initial = b.moments().front();
    b.run(1);
    auto final = b.moments().front();
    CHECK(b.counters().evap > 8);
    CHECK(initial.atoms == final.atoms);
    CHECK(std::abs(final.energy / initial.energy - 1) < 1e-12);
    Boxes small(m, 1, 1, 1.e24, 40, 1.e-8, 73, {20}, 5000, 2);
    // Failure must remain safe even when subsequent steps are queued.
    CHECK_THROWS_AS(small.run(3), std::runtime_error);
}

TEST_CASE("Cluster thermostat preserves monomer momentum and cluster state",
          "[cluster][cluster-smoke]") {
    Model m;
    Boxes b(m, 4, 128, 1e24, 40, 1e-10, 431, {2, 7, 50}, 80);
    auto before = read(b.ws.cur.v, b.size());
    auto acc = b.ws.time;
    b.ws.bath_state(b.size(), acc, nullptr);
    auto moments = read(acc, 5);
    REQUIRE(moments[0] == 4 * 125);
    Velocity u{moments[1] / moments[0], moments[2] / moments[0], moments[3] / moments[0]};
    b.ws.bath_scale(b.p, b.size(), u, 1.5, nullptr);
    auto after = read(b.ws.cur.v, b.size());
    b.ws.bath_state(b.size(), acc, nullptr);
    auto final = read(acc, 5);
    for (int c = 0; c < 4; ++c)
        for (int i = c * 128; i < c * 128 + 3; ++i) CHECK((after[i] - before[i]).norm2() == 0.);
    for (int j = 1; j < 4; ++j) CHECK(std::abs(final[j] - moments[j]) < 1e-9);
    double bulk = u.norm2() * moments[0];
    CHECK(std::abs((final[4] - bulk) / (moments[4] - bulk) - 2.25) < 1e-12);
}
