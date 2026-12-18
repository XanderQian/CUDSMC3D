// Independent 0-D periodic boxes share one launch. In a homogeneous cell
// free flight is the identity on the collision state. Transport, real wall
// flight and wire-format permutations are exercised separately.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <hdf5.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include "cluster/output.hpp"
#include "cluster/regularization.hpp"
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
          const std::vector<int>& sizes = {}, double tc = 0, int extra = 2, int csd_values = 0)
        : cells(nc), ppc(np), cap(nc * np * extra), density(rho), dt(timestep), seed(key),
          arena(Workspace::fixed(cap, nc, m) + (Workspace::per_slot() + 2 * sizeof(Particle)) * cap +
                (Workspace::per_cell() + 2 * sizeof(int)) * nc + csd_values * sizeof(double) + 8192) {
        ws.allocate(arena, m, cap, nc, nullptr, csd_values);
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

    // For omega=1/2 the collision CDF has an elementary antiderivative.
    m.nucleation_kernel = NucleationKernel::Cutoff;
    m.omega = .5;
    m.Ecut_factor = 1.25;
    for (double b : {-2., -1.5, -.9493, 0.}) {
        m.kr_b = b;
        const double scale = cutoff_rate(m, 100);
        const double u = m.Ecut_factor * m.D2_K / 100;
        const double cdf = 1 - (1 + u) * std::exp(-u);
        const double expected = 2 * m.kr(100) / m.mean11(100);
        CHECK_THAT(scale * cdf / expected, WithinRel(1., 2e-15));
        CHECK(Rates(m).P_dim_raw(m, m.D2(), 1., scale) == scale);
        CHECK(Rates(m).P_dim_raw(m, m.Ecut_factor * m.D2(), 1., scale) == 0.);
    }
}

TEST_CASE("Cluster regularized VHS normalization over 10 to 1000 K", "[cluster][cluster-smoke]") {
    // Independent Simpson integration in z = u^8, z = E/(kT).
    // This avoids both the log-energy rule and its panel expansion.
    Model m;
    m.nucleation_kernel = NucleationKernel::Regularized;
    for (double factor : {.5, 1., 4.}) {
        m.ereg_factor = factor;
        Regularization table(m);
        Rates rates(m);
        double worst = 0;
        for (int j = 0; j <= 100; ++j) {
            const double t = 10 * std::pow(100., j / 100.);
            const double scale = table.rate(m, t);
            const double density = 1.25e26;
            CHECK(rates.P_dim_raw(m, 0, density, scale) == density * scale);
            constexpr int n = 4096;
            const long double a = 2.5L - m.omega, du = 1.75L / n;
            long double integral = 0;
            for (int i = 1; i < n; ++i) {
                const long double u = i * du, z = std::pow(u, 8);
                const double p = rates.P_dim_raw(m, double(z * kBoltzmann * t), density, scale);
                integral += (i % 2 ? 4 : 2) * p * 8 * std::pow(u, 8 * a - 1) * std::exp(-z);
            }
            const long double avg = integral * du / (3 * std::tgamma(a));
            const double expected = 2 * m.kr(t) * density / m.mean11(t);
            worst = std::max(worst, double(std::abs(avg / expected - 1)));
        }
        std::printf("regularized ereg_factor=%g worst relative VHS error=%.4g\n", factor, worst);
        CHECK(worst < 3e-15);
    }
}

TEST_CASE("Cluster GPU uses cell EMA for bounded probabilities", "[cluster][cluster-smoke]") {
    // Two equal and opposite monomers have Er=3kT. With no third body
    // the pair stays elastic, so every accepted encounter has the same Er.
    using K = NucleationKernel;
    Model m;
    m.nucleation_kernel = GENERATE(K::Cutoff, K::Regularized);
    m.ema_alpha = .5;
    constexpr int nc = 100;
    constexpr double density = 1.25e26;
    Boxes b(m, nc, 2, density, 10, 80 / (density * m.mean11(10)), 27182);
    auto temp = [](int i) { return 10. + 10. * i; };
    for (double multiplier : {1.5, .5}) {
        std::vector<Velocity> v(2 * nc);
        for (int i = 0; i < nc; ++i) {
            const double speed = std::sqrt(3 * kBoltzmann * temp(i) * multiplier / m.m1);
            v[2 * i] = {speed, 0., 0.};
            v[2 * i + 1] = {-speed, 0., 0.};
        }
        put(b.ws.cur.v, v);
        ck(cudaMemset(b.ws.stats, 0, nc * sizeof(Counters)));
        b.run(1);
    }
    const auto stats = read(b.ws.stats, nc);
    const Regularization reg(m);
    for (int i = 0; i < nc; ++i) {
        const double t = temp(i), er = 1.5 * kBoltzmann * t;
        const double scale = m.nucleation_kernel == K::Cutoff ? cutoff_rate(m, t) : reg.rate(m, t);
        const double expected = Rates(m).P_dim_raw(m, er, density, scale);
        CAPTURE(m.nucleation_kernel, t);
        CHECK(stats[i].collisions > 0);
        if (expected) CHECK_THAT(stats[i].peak, Catch::Matchers::WithinRel(expected, 1e-13));
        else CHECK(stats[i].peak == 0);
    }
}

TEST_CASE("Cluster Patel high-density throat rate and saturation", "[cluster][throat]") {
    Model m;
    constexpr double t = 112.5, density = 1.25e26;
    m.nucleation_kernel = GENERATE(NucleationKernel::Tce, NucleationKernel::Cutoff,
                                   NucleationKernel::Regularized);
    m.tiered = GENERATE(false, true);
    // With the default 10x dimer boost, E_reg = 4 D2 keeps the raw
    // probability below .2 even at zero energy in the throat.
    if (m.tiered && m.nucleation_kernel == NucleationKernel::Regularized) m.ereg_factor = 4.;
    CAPTURE(m.nucleation_kernel, m.tiered);
    // Reset the same equilibrium population between short exposures, giving
    // independent NTC draws without measuring depletion or reverse reactions.
    constexpr int repeats = 64;
    Boxes b(m, 1024, 1024, density, t, .25 / (density * m.mean11(t)), 57831);
    const int n = b.size();
    const auto particles = read(b.p, n);
    const auto offsets = read(b.off, b.cells + 1);
    for (int i = 0; i < repeats; ++i) {
        put(b.p, particles);
        put(b.off, offsets);
        b.ws.init(b.p, 0, n, nullptr);
        b.run(1);
    }
    const auto x = b.counters();
    const double rate = (density / n) * x.nuc * m.weight(1) / (b.dt * repeats);
    const double target = m.kr(t) * density * density * density;
    std::printf("throat kernel=%d W2=%g nuc=%ld peak=%.8g clips=%ld rate=%.8g target=%.8g ratio=%.7f\n",
                int(m.nucleation_kernel), m.weight(1), x.nuc, x.peak, x.clips, rate, target, rate / target);
    if (m.nucleation_kernel == NucleationKernel::Tce) {
        CHECK(x.clips > 0);
        CHECK(x.peak > 1);
    } else {
        CHECK(x.clips == 0);
        CHECK(x.peak < .2);
        CHECK(std::abs(rate / target - 1) < .02);
    }
}

TEST_CASE("Cluster 1A uniform isolated conservation", "[cluster][1a]") {
    Model m;
    m.nucleation_kernel = GENERATE(NucleationKernel::Tce, NucleationKernel::Cutoff,
                                   NucleationKernel::Regularized);
    CAPTURE(m.nucleation_kernel);
    std::printf("kernel=%d\n", int(m.nucleation_kernel));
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
    m.nucleation_kernel = GENERATE(NucleationKernel::Tce, NucleationKernel::Cutoff,
                                   NucleationKernel::Regularized);
    CAPTURE(m.nucleation_kernel);
    std::printf("kernel=%d\n", int(m.nucleation_kernel));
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
    m.nucleation_kernel = GENERATE(NucleationKernel::Tce, NucleationKernel::Cutoff,
                                   NucleationKernel::Regularized);
    CAPTURE(m.nucleation_kernel);
    std::printf("kernel=%d\n", int(m.nucleation_kernel));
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

TEST_CASE("Cluster fine size edges and radial histogram tiles", "[cluster][cluster-smoke]") {
    std::vector<int> sizes(65536);
    std::iota(sizes.begin(), sizes.end(), 1);
    sizes.push_back(100000);
    for (int n = 1; n <= 65536; ++n) {
        int k = csd_bin(n);
        if (k < 0 || k >= csd_bins || n < csd_edge(k) || n >= csd_edge(k + 1))
            FAIL("inconsistent edges for size " << n);
    }
    std::vector<CsdStation> stations{{"fine", .5, 1., 1., 20}};
    Model m;
    Boxes b(m, 1, int(sizes.size()), 1e20, 80., 1e-10, 181, sizes, 0., 2, csd_size(stations));
    Grid g{};
    g.hi = g.ghi = {1., 1., 1.};
    g.n_global = {1, 20, 1};
    g.inv_dx = {1., 20., 1.};
    auto p = read(b.p, b.ppc);
    for (auto& q : p) q.x = {.5f, .99f, 0.f};
    put(b.p, p);
    b.ws.sample_csd(stations, b.p, b.ppc, g, true, false, nullptr);
    std::vector<double> expected(csd_size(stations));
    for (int k = 0; k < csd_bins - 1; ++k)
        expected[19 * csd_bins + k] = csd_edge(k + 1) - csd_edge(k);
    expected.back() = 2;
    const auto actual = read(b.ws.csd, csd_size(stations));
    for (int k = 0; k < int(expected.size()); ++k)
        if (actual[k] != expected[k]) FAIL("CSD bin " << k << " contains " << actual[k]
                                         << " instead of " << expected[k]);
    b.ws.measure(b.off, 1, true, nullptr);
    double m2 = 0;
    for (int n : sizes)
        if (n > 1) m2 += double(n) * n;
    CHECK(read(b.ws.samples, 1).front().clu_m2 == m2);
}

TEST_CASE("Cluster HDF5 Rayleigh moments and CSD across ranks", "[cluster][cluster-optics][cluster-smoke]") {
    // Run the same fixture under mpirun. Each rank owns a different number
    // of copies of the mixture. The second station spans only half of rank 0.
    int init, rank, ranks;
    MPI_Initialized(&init);
    if (!init) {
        MPI_Init(nullptr, nullptr);
        std::atexit([] { MPI_Finalize(); });
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int id = int(getpid());
    MPI_Bcast(&id, 1, MPI_INT, 0, MPI_COMM_WORLD);
    const bool axial = GENERATE(false, true);
    CAPTURE(axial, rank, ranks);
    Config cfg;
    cfg.axisymmetric = cfg.radial_weight = axial;
    cfg.cluster.on = cfg.cluster.tiered = true;
    for (int k = 1; k < bins; ++k)
        cfg.cluster.tier_weights[k] = k == 1 ? .5 : k == 2 ? .25 : .125;
    cfg.csd_stations = {{"full", .5 * ranks, double(ranks), 2., 2}, {"half", .25, .5, 2., 2}};
    cfg.output_prefix = (std::filesystem::temp_directory_path() /
                         ("dsmc-optics-" + std::to_string(id) + (axial ? "-xr" : "-xyz"))).string();
    Grid g{};
    g.n_cells = 2;
    g.n_local = {1, 2, 1};
    g.n_global = {ranks, 2, 1};
    g.i0[0] = rank;
    g.glo = axial ? Velocity{0, 0, 0} : Velocity{0, -2, -2};
    g.ghi = {double(ranks), 2., axial ? 1. : 2.};
    g.lo = g.glo;
    g.hi = g.ghi;
    g.lo[0] = rank;
    g.hi[0] = rank + 1;
    g.dx = axial ? Velocity{1, 1, 1} : Velocity{1, 2, 4};
    for (int d = 0; d < 3; ++d) g.inv_dx[d] = 1 / g.dx[d];
    g.cell_vol = g.dx[1] * g.dx[2];

    std::vector<int> mixture;
    for (int i = 0; i <= rank; ++i) mixture.insert(mixture.end(), {1, 2, 10, 100});
    const int count = csd_size(cfg.csd_stations);
    Boxes b(cfg.cluster, 2, int(mixture.size()), 1e24, 80, 1e-10, 7, mixture, 80, 2, count);
    constexpr double fn = 8;
    axis::Context rings;
    Arena aux(axis::Context::storage(2, 2, cfg) + axis::Buffers::scan_storage(b.cap) + 4096);
    auto frac = aux.carve<float>(2);
    put(frac, std::vector{1.f, 1.f});
    if (axial) {
        rings.allocate(aux, b.cap, 2, 2, cfg);
        rings.setup(cfg, g, fn, nullptr);
    }
    auto particles = read(b.p, b.size());
    for (float x : {.25f, .75f}) {
        for (int i = 0; i < b.ppc * 2; ++i) {
            int j = i / b.ppc;
            particles[i].x = axial ? Vec<float, 3>{rank + x, j + .5f, 0}
                                   : Vec<float, 3>{rank + x, j ? .125f : -.125f, j + .5f};
        }
        put(b.p, particles);
        b.ws.measure(b.off, 2, true, nullptr);
        b.ws.sample_csd(cfg.csd_stations, b.p, b.ppc * 2, g, axial, axial, nullptr);
    }
    cluster::output(b.ws, frac, g, cfg, 2, fn, 2, 2, nullptr, axial ? &rings : nullptr);
    CHECK(read(b.ws.csd, count) == std::vector<double>(count));
    for (const auto& sample : read(b.ws.samples, 2)) CHECK(sample.clu_m2 == 0.);
    if (rank) return;

    const auto base = cfg.output_prefix + "_000002";
    const hid_t h = H5Fopen((base + ".h5").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(h >= 0);
    auto field = [&](const char* path) {
        const hid_t ds = H5Dopen2(h, path, H5P_DEFAULT);
        REQUIRE(ds >= 0);
        const hid_t space = H5Dget_space(ds);
        std::vector<double> values(H5Sget_simple_extent_npoints(space));
        REQUIRE(H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
        H5Sclose(space);
        H5Dclose(ds);
        return values;
    };
    const auto total = field("rayleigh_m2"), cluster_only = field("rayleigh_clu_m2");
    const auto clu = field("n_clu"), mean = field("N_ave");
    const auto full = field("/csd/full/f"), half = field("/csd/half/f");
    const auto edges = field("/csd/full/size_edges");
    CHECK(field("/csd/full/radial_edges") == std::vector<double>{0, 1, 2});
    REQUIRE(edges.size() == csd_bins + 1);
    CHECK(edges[45] == 99);
    CHECK(edges[120] == 65536);
    CHECK(std::isinf(edges.back()));
    REQUIRE(full.size() == 2 * csd_bins);
    REQUIRE(half.size() == full.size());
    int samples = 0;
    const auto attr = H5Aopen_by_name(h, "/csd/full", "sample_count", H5P_DEFAULT, H5P_DEFAULT);
    REQUIRE(H5Aread(attr, H5T_NATIVE_INT, &samples) >= 0);
    CHECK(samples == 2);
    H5Aclose(attr);
    H5Fclose(h);
    std::ifstream xml(base + ".xdmf");
    const std::string text{std::istreambuf_iterator<char>(xml), {}};
    CHECK(text.find(".h5:rayleigh_m2<") != std::string::npos);
    CHECK(text.find(".h5:rayleigh_clu_m2<") != std::string::npos);
    std::filesystem::remove(base + ".h5");
    std::filesystem::remove(base + ".xdmf");

    // One mixture has 7/8 clusters, 16 bound atoms and M2_clu = 1277.
    constexpr double dp = 1277 * .875 / (16 * 16);
    double worst = 0;
    auto compare = [&](double got, double expected) {
        if (!expected) CHECK(got == 0);
        else {
            REQUIRE(std::isfinite(got));
            worst = std::max(worst, std::abs(got / expected - 1));
        }
    };
    for (int j = 0; j < 2; ++j) {
        const double weight = axial ? (j + .5) / 2 : 1.;
        const double area = cluster::pi * (2 * j + 1);
        for (int i = 0; i < ranks; ++i) {
            const int c = j * ranks + i;
            const double density = fn * weight * (i + 1) / (axial ? area : 8.);
            compare(total.at(c), 1278 * density);
            compare(cluster_only.at(c), 1277 * density);
            compare(cluster_only[c] / (clu.at(c) * mean.at(c) * mean[c]), dp);
        }
        for (int k = 0; k < csd_bins; ++k) {
            const double w = k == 0 ? 1 : k == 1 ? .5 : k == 9 ? .25 : k == 45 ? .125 : 0;
            const double density = fn * weight * w / area;
            compare(full[j * csd_bins + k], density * (ranks + 1) / 2);
            compare(half[j * csd_bins + k], density);
        }
    }
    std::printf("optics axial=%d ranks=%d Dp=%.10g max relative error=%.4g\n", axial, ranks, dp, worst);
    CHECK(worst < 2e-15);
}
