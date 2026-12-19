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
#include "jet_fixture.hpp"
#include "condensation/ClusterDiagnostics.hpp"
#include "condensation/NucleationNormalization.hpp"
#include "cuda/GasDynamicsKernels.cuh"
#include "kinetics/BinaryCollisions.hpp"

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
    DeviceMemoryPool arena;
    ClusterSimulationState ws;
    SimulationParticle *p, *alt;
    int *off, *count;
    // Seed sizes replace the first entries in each box.
    Boxes(ClusterPhysicsModel m, int nc, int np, double rho, double t, double timestep, unsigned key,
          const std::vector<int>& sizes = {}, double tc = 0, int extra = 2, int csd_values = 0,
          const GasMixture& gas = {}, int carriers = 0)
        : cells(nc), ppc(np), cap(nc * np * extra), density(rho), dt(timestep), seed(key),
          arena(ClusterSimulationState::fixed(cap, nc, m, gas.n > 1) + (ClusterSimulationState::per_slot() + 2 * sizeof(SimulationParticle)) * cap +
                (ClusterSimulationState::per_cell(gas.n > 1) + 2 * sizeof(int)) * nc + csd_values * sizeof(double) + 8192) {
        ws.allocate(arena, m, cap, nc, nullptr, csd_values, gas);
        p = arena.allocate<SimulationParticle>(cap);
        alt = arena.allocate<SimulationParticle>(cap);
        off = arena.allocate<int>(nc + 1);
        count = arena.allocate<int>(nc);
        std::vector<int> offsets(nc + 1), n(nc * np), tier(nc * np);
        std::vector<double> e(nc * np), w(nc * np);
        std::vector<Velocity> v(nc * np);
        std::vector<SimulationParticle> particles(nc * np);
        std::mt19937_64 rng(key);
        std::normal_distribution<double> normal;
        std::uniform_real_distribution<float> u;
        for (int i = 0; i < nc * np; ++i) {
            int k = i % np;
            n[i] = k < int(sizes.size()) ? sizes[k] : 1;
            tier[i] = bin(n[i]);
            w[i] = m.weight(tier[i]);
            auto& q = particles[i];
            q.species = m.condensable_species;
            if (k >= np - carriers) {
                if (n[i] != 1 || gas.n < 2) throw std::runtime_error("invalid carrier fixture");
                int sp = (np - 1 - k) % (gas.n - 1);
                q.species = sp + (sp >= m.condensable_species);
                const auto& a = gas.sp[q.species];
                auto mode = [&](double z) {
                    return z ? std::gamma_distribution<double>(.5 * z)(rng) * kBoltzmann * t : 0.;
                };
                q.e_rot = mode(a.zeta_rot);
                q.e_vib = mode(a.zeta_vib);
                e[i] = double(q.e_rot) + q.e_vib;
            }
            double mass = q.species == m.condensable_species ? m.m1 : gas.sp[q.species].mass;
            double sigma = sqrt(kBoltzmann * t / (n[i] * mass));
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
        CartesianBlock box{};
        box.hi = box.ghi = {1.e-6, 1.e-6, 1.e-6};
        box.wrap_face.fill(1);
        for (int it = 0; it < steps; ++it) {
            if (fly) ws.move_box(p, size(), box, {}, {}, dt, seed, step, nullptr);
            ws.step(p, alt, off, count, cells, nullptr, density / ppc, dt, seed, ++step, nullptr);
        }
        int alive = size();
        REQUIRE(alive > 0);
    }
    std::vector<ClusterCellMoments> moments() {
        ws.measure(off, cells, false, nullptr, nullptr, p);
        return read(ws.moments, cells);
    }
    ClusterReactionCounters counters() {
        ClusterReactionCounters x{};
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
    ClusterPhysicsModel m;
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
    ClusterReactionRates r(m);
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
        CHECK(ClusterReactionRates(m).P_dim_raw(m, m.D2(), 1., scale) == scale);
        CHECK(ClusterReactionRates(m).P_dim_raw(m, m.Ecut_factor * m.D2(), 1., scale) == 0.);
    }
}

TEST_CASE("Cluster regularized VHS normalization over 10 to 1000 K", "[cluster][cluster-smoke]") {
    // Independent Simpson integration in z = u^8, z = E/(kT).
    // This avoids both the log-energy rule and its panel expansion.
    ClusterPhysicsModel m;
    m.nucleation_kernel = NucleationKernel::Regularized;
    for (double factor : {.5, 1., 4.}) {
        m.ereg_factor = factor;
        RegularizedNucleationTable table(m);
        ClusterReactionRates rates(m);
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
    ClusterPhysicsModel m;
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
        ck(cudaMemset(b.ws.stats, 0, nc * sizeof(ClusterReactionCounters)));
        b.run(1);
    }
    const auto stats = read(b.ws.stats, nc);
    const RegularizedNucleationTable reg(m);
    for (int i = 0; i < nc; ++i) {
        const double t = temp(i), er = 1.5 * kBoltzmann * t;
        const double scale = m.nucleation_kernel == K::Cutoff ? cutoff_rate(m, t) : reg.rate(m, t);
        const double expected = ClusterReactionRates(m).P_dim_raw(m, er, density, scale);
        CAPTURE(m.nucleation_kernel, t);
        CHECK(stats[i].collisions > 0);
        if (expected) CHECK_THAT(stats[i].peak, Catch::Matchers::WithinRel(expected, 1e-13));
        else CHECK(stats[i].peak == 0);
    }
}

TEST_CASE("Cluster Patel high-density throat rate and saturation", "[cluster][throat]") {
    ClusterPhysicsModel m;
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
    ClusterPhysicsModel m;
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
        dp = std::max(dp, sqrt((final[i].momentum - initial[i].momentum).normSquared() /
                               initial[i].momentum.normSquared()));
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
    ClusterPhysicsModel m;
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
    ClusterPhysicsModel m;
    m.nucleation = m.sticking = m.evaporation = m.dimer_dissoc = m.coalescence = false;
    // Increase the frequency of the same LB operator to speed relaxation.
    m.Zc = 1.;
    std::vector<int> sizes;
    for (int n : {2, 10, 100, 1000}) sizes.insert(sizes.end(), 4, n);
    Boxes b(m, 512, 256, 5e24, 50, 1e-10, 23456, sizes, 200);
    double energy = 0, dof = 0;
    for (auto& z : b.moments()) {
        energy += .5 * m.m1 * (z.all_v2 - z.momentum.normSquared() / z.atoms) + z.internal;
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
            tg += m.m1 * (s.mono_v2 - s.mono_v.normSquared() / s.mon) / (3 * kBoltzmann * (s.mon - 1));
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
    ClusterPhysicsModel m;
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
        auto get = [k](const ClusterCellMoments& z) {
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
        void add(const ClusterCellMoments& z) {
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
    auto run = [](ClusterPhysicsModel m) {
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
    ClusterPhysicsModel m;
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
    ClusterPhysicsModel m;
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
    ClusterPhysicsModel m;
    m.alpha_int = .8;
    std::vector<int> sizes;
    for (int n : {1, 10, 100, 1000}) sizes.insert(sizes.end(), np, n);
    Boxes b(m, 1, 4 * np, 1e24, 40, .18 / sqrt(kBoltzmann * tw / m.m1), 13642, sizes, 40);
    CartesianBlock g{};
    g.hi = g.ghi = {1, 1, 1};
    g.phys_face.fill(1);
    BoundaryParameters bc;
    bc.T.fill(tw);
    std::array<BoundaryKind, 6> wall;
    wall.fill(BoundaryKind::WallDiffuse);
    double tr[4]{}, internal[4]{};
    int samples = 0;
    for (int step = 1; step <= 1800; ++step) {
        b.ws.move_box(b.p, 4 * np, g, bc, wall, b.dt, b.seed, step, nullptr);
        if (step <= 1200 || step % 60) continue;
        ++samples;
        auto v = read(b.ws.cur.v, 4 * np);
        auto e = read(b.ws.cur.ceint, 4 * np);
        for (int j = 0; j < 4 * np; ++j) {
            tr[j / np] += v[j].normSquared() * sizes[j] * m.m1 / (3 * kBoltzmann);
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
    ClusterPhysicsModel m;
    m.tiered = true;
    m.alpha_int = 0;
    Boxes b(m, 1, 5, 1e24, 80, 1e-3, 112, {1, 10, 100, 1000, 2}, 60);
    auto& ws = b.ws;
    auto v = read(ws.cur.v, 5);
    auto e = read(ws.cur.ceint, 5);
    auto a = read(b.p, 5);
    for (auto& q : a) q.flag = sentFlag(0, 0);
    put(b.p, a);
    CartesianBlock g{};
    g.hi = g.ghi = {1, 1, 1};
    g.wrap_face.fill(1);
    put(ws.list, std::vector{3, 4, 2, 1, 0});
    auto wire = reinterpret_cast<SimulationParticle*>(ws.product);
    ws.pack(b.p, ws.list, wire, 5, g, 0, 0, nullptr);
    ws.append(b.p, 0, wire, 5, nullptr);
    // One deleted entry and one subsequent sorted permutation.
    a = read(b.p, 5);
    for (const auto& q : a) REQUIRE(q.flag == 0);
    a[1].flag = deadFlag();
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
        CHECK((u[k] - v[i]).normSquared() == 0.);
        CHECK(t[k] == bin(n[k]));
        CHECK(w[k] == m.weight(t[k]));
    }
    g.wrap_face.fill(0);
    g.phys_face.fill(1);
    BoundaryParameters walls;
    walls.T.fill(300);
    for (int k = 0; k < 4; ++k) {
        a[k].flag = 0;
        a[k].x = {.5f, .5f, .5f};
        a[k].x[0] = u[k][0] > 0 ? .999999f : .000001f;
    }
    put(b.p, a);
    ws.move_box(b.p, 4, g, walls, {}, 1e-4, 324, 11, nullptr);
    CHECK(read(ws.cur.ceint, 4) == energy);
    CHECK((read(ws.cur.v, 4)[1] - u[1]).normSquared() > 0);
}

TEST_CASE("Cluster V100 collision throughput", "[cluster][cluster-bench]") {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0));
    for (int np : {64, 1024, 8192}) {
        ClusterPhysicsModel m;
        const bool throat = np == 8192;
        const int nc = throat ? 64 : 1048576 / np;
        const int steps = throat ? 120 : 300;
        std::vector<int> sizes{2, 5, 10};
        if (throat) {
            // Reactive 4 bar, 150 K boxes. Seed dimers and 64..191-mers
            // to exercise both mixed and cluster-cluster proposals.
            m.tiered = true;
            for (int k = 1; k < bins; ++k) m.tier_weights[k] = .2;
            m.nucleation_kernel = NucleationKernel::Cutoff;
            m.Ps0 = .3;
            m.Pcoal = .5;
            sizes.assign(128, 2);
            for (int i = 0; i < 1024; ++i) sizes.push_back(64 + i % 128);
        }
        Boxes b(m, nc, np, throat ? 4.e5 / (150 * kBoltzmann) : 5.e24, throat ? 150 : 40,
                throat ? 1.e-11 : 1.e-10, 6123, sizes, throat ? 55 : 40, throat ? 4 : 2);
        b.run(20);
        auto a = b.counters();
        auto start = std::chrono::steady_clock::now();
        b.run(steps);
        double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        auto z = b.counters();
        auto attempts = z.attempts - a.attempts, accepted = z.collisions - a.collisions;
        std::printf("bench %s cells=%d ppc=%d steps=%d sec=%.6f attempts=%ld collisions=%ld attempts/s=%.6g "
                    "collisions/s=%.6g\n",
                    prop.name, nc, np, steps, sec, attempts, accepted, attempts / sec, accepted / sec);
        CHECK(attempts >= accepted);
        CHECK(accepted > 0);
        if (throat) {
            CHECK(z.stick > a.stick);
            CHECK(z.coal > a.coal);
            CHECK(z.diss > a.diss);
            CHECK(z.evap > a.evap);
        }
    }
}

TEST_CASE("Cluster competitive dissociation and saturation", "[cluster][cluster-smoke]") {
    ClusterPhysicsModel m;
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
    ClusterPhysicsModel m;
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
    ClusterPhysicsModel m;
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
        for (int i = c * 128; i < c * 128 + 3; ++i) CHECK((after[i] - before[i]).normSquared() == 0.);
    for (int j = 1; j < 4; ++j) CHECK(std::abs(final[j] - moments[j]) < 1e-9);
    double bulk = u.normSquared() * moments[0];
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
    std::vector<SizeDistributionStation> stations{{"fine", .5, 1., 1., 20}};
    ClusterPhysicsModel m;
    Boxes b(m, 1, int(sizes.size()), 1e20, 80., 1e-10, 181, sizes, 0., 2, csd_size(stations));
    CartesianBlock g{};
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
    SimulationConfig cfg;
    cfg.axisymmetric = cfg.radial_weight = axial;
    cfg.cluster.on = cfg.cluster.tiered = true;
    for (int k = 1; k < bins; ++k)
        cfg.cluster.tier_weights[k] = k == 1 ? .5 : k == 2 ? .25 : .125;
    cfg.csd_stations = {{"full", .5 * ranks, double(ranks), 2., 2}, {"half", .25, .5, 2., 2}};
    cfg.output_prefix = (std::filesystem::temp_directory_path() /
                         ("dsmc-optics-" + std::to_string(id) + (axial ? "-xr" : "-xyz"))).string();
    CartesianBlock g{};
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
    axis::AxisymmetricDomain rings;
    DeviceMemoryPool aux(axis::AxisymmetricDomain::storage(2, 2, cfg) + axis::AxisymmetricBuffers::scan_storage(b.cap) + 4096);
    auto frac = aux.allocate<float>(2);
    put(frac, std::vector{1.f, 1.f});
    if (axial) {
        rings.allocate(aux, b.cap, 2, 2, cfg);
        rings.setup(cfg, g, fn, nullptr);
    }
    auto particles = read(b.p, b.size());
    for (float x : {.25f, .75f}) {
        for (int i = 0; i < b.ppc * 2; ++i) {
            int j = i / b.ppc;
            particles[i].x = axial ? math::Vector<float, 3>{rank + x, j + .5f, 0}
                                   : math::Vector<float, 3>{rank + x, j ? .125f : -.125f, j + .5f};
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

namespace {
GasMixture helium(const ClusterPhysicsModel& m) {
    GasMixture gas;
    gas.n = 2;
    gas.sp[m.condensable_species] = preset::Ar;
    gas.sp[m.condensable_species].mass = m.m1;
    gas.sp[1 - m.condensable_species] = preset::He;
    return gas;
}

ClusterPhysicsModel bykov_model() {
    ClusterPhysicsModel m;
    m.binding_model = BindingEnergyModel::BykovTable;
    m.sticking_model = StickingProbabilityModel::ZhongTable;
    m.phase_state = true;
    m.three_body_max_size = 8;
    m.r_offset = 3.76e-10;
    m.nucleation_kernel = NucleationKernel::Cutoff;
    return m;
}

// Independent per-cell sums from the raw FP64 arrays and particle species.
// This catches a matching mistake in the GPU collision and moment routines.
struct Inventory {
    std::array<long long, maxSpeciesCount> counts{};
    Velocity p{};
    // Binding and thermal sums can nearly cancel in a cold box.
    long double energy = 0;
};
std::vector<Inventory> inventory(Boxes& b, const GasMixture& gas) {
    const auto& m = b.ws.model;
    const int n = b.size();
    auto off = read(b.off, b.cells + 1);
    auto ps = read(b.p, n);
    auto v = read(b.ws.cur.v, n);
    auto sizes = read(b.ws.cur.csize, n);
    auto weights = read(b.ws.cur.cwfac, n);
    auto e = read(b.ws.cur.ceint, n);
    std::vector<Inventory> out(b.cells);
    bool valid = true;
    for (int c = 0; c < b.cells; ++c) {
        auto& s = out[c];
        for (int i = off[c]; i < off[c + 1]; ++i) {
            int sp = ps[i].species, g = sizes[i];
            if (sp >= gas.n) FAIL("invalid species index");
            bool vapor = sp == m.condensable_species;
            valid &= weights[i] == 1 && g >= 1 && (vapor || g == 1) && e[i] >= 0;
            double mass = vapor ? g * m.m1 : gas.sp[sp].mass;
            s.counts[sp] += g;
            s.p += v[i] * mass;
            long double v2 = 0;
            for (int d = 0; d < 3; ++d)
                v2 += static_cast<long double>(v[i][d]) * v[i][d];
            s.energy += .5L * mass * v2 + e[i] - m.bind(g);
        }
    }
    REQUIRE(valid);
    return out;
}
void conservation(Boxes& b, const GasMixture& gas, int steps) {
    auto before = inventory(b, gas);
    b.run(steps);
    auto after = inventory(b, gas);
    auto z = b.moments();
    double dp = 0, de = 0;
    for (int c = 0; c < b.cells; ++c) {
        REQUIRE(before[c].counts == after[c].counts);
        CHECK(z[c].atoms == after[c].counts[b.ws.model.condensable_species]);
        CAPTURE(c, before[c].energy, after[c].energy);
        CHECK_THAT(double(z[c].energy / after[c].energy), Catch::Matchers::WithinRel(1., 1.e-12));
        dp = std::max(dp, sqrt((after[c].p - before[c].p).normSquared() / before[c].p.normSquared()));
        double err = double((after[c].energy - before[c].energy) / before[c].energy);
        REQUIRE(std::isfinite(err));
        de = std::max(de, std::abs(err));
    }
    auto x = b.counters();
    std::printf("Stage2 gmax=%d species=%d steps=%d dp=%.5g de=%.5g nuc=%ld stick=%ld "
                "diss=%ld heat=%ld evap=%ld coal=%ld peak=%.5g clips=%ld\n",
                b.ws.model.three_body_max_size, gas.n, steps, dp, de, x.nuc, x.stick, x.diss,
                x.heat, x.evap, x.coal, x.peak, x.clips);
    CHECK(dp < 1.e-11);
    CHECK(de < 1.e-11);
    CHECK(x.clips == 0);
    CHECK(x.peak <= 1.);
    if (steps >= 5000) {
        CHECK(x.nuc > 0);
        CHECK(x.stick > 0);
        CHECK(x.diss > 0);
        CHECK(x.evap > 0);
        CHECK(x.coal > 0);
        CHECK(x.heat > 0);
    }
}
} // namespace

TEST_CASE("Stage2 three-body carrier and polyatomic recoil", "[cluster][stage2][cluster-smoke]") {
    ClusterPhysicsModel m = bykov_model();
    m.condensable_species = 1;
    m.carrier_efficiency = 2;
    auto gas = helium(m);
    gas.n = 3;
    gas.sp[2] = preset::N2;
    gas.sp[2].zeta_rot = 3;
    m.Zc = gas.sp[2].z_rot = gas.sp[2].z_vib = 1;
    for (auto kernel :
         {NucleationKernel::Cutoff, NucleationKernel::Regularized, NucleationKernel::Tce}) {
        m.nucleation_kernel = kernel;
        Boxes b(m, 8, 48, 1.e26, 75, 2.e-12, 3081, {2, 2, 3, 4, 7, 8, 13, 19, 21}, 50, 2, 0, gas,
                18);
        conservation(b, gas, 24);
        CHECK(b.counters().heat > 0);
    }
}

TEST_CASE("Stage2 isolated Ar-He and Bykov Model 1 conservation", "[cluster][stage2][stage2-1a]") {
    for (int setup : {0, 1, 2}) {
        auto m = setup ? bykov_model() : ClusterPhysicsModel{};
        m.nucleation_kernel = NucleationKernel::Regularized;
        auto gas = setup == 1 ? GasMixture{} : helium(m);
        Boxes b(m, 32, 160, 1.e25, 65, 1.5e-11, 24680,
                {2, 2, 2, 3, 3, 4, 5, 7, 8, 9, 10, 13, 19, 20, 23}, 95, 3, 0, gas,
                setup == 1 ? 0 : 64);
        conservation(b, gas, 5000);
    }
}

TEST_CASE("Stage2 helium equilibrates Ar clusters", "[cluster][stage2][stage2-2a]") {
    ClusterPhysicsModel m;
    m.nucleation = m.sticking = m.coalescence = m.dimer_dissoc = m.evaporation = false;
    m.Zc = 1;
    auto gas = helium(m);
    std::vector<int> sizes;
    for (int g : {2, 10, 100})
        sizes.insert(sizes.end(), 4, g);
    Boxes b(m, 512, 128, 4.e24, 60, 1.2e-10, 13073, sizes, 175, 2, 0, gas, 116);
    double e = 0, dof = 0;
    std::vector<Velocity> bulk;
    for (auto& z : b.moments()) {
        double mass = z.atoms + 116 * preset::He.mass / m.m1;
        bulk.push_back(z.momentum / mass);
        e += z.energy - .5 * m.m1 * z.momentum.normSquared() / mass;
        for (int g : sizes)
            e += m.bind(g);
        dof += 3 * (b.ppc - 1) + z.dof;
    }
    double teq = 2 * e / (dof * kBoltzmann);
    b.run(1400);
    double t[3]{}, tr[3]{}, tg = 0;
    constexpr int ns = 40;
    for (int j = 0; j < ns; ++j) {
        b.run(20);
        auto eint = read(b.ws.cur.ceint, b.size());
        auto v = read(b.ws.cur.v, b.size());
        for (int c = 0; c < b.cells; ++c)
            for (int k = 0; k < 12; ++k) {
                t[k / 4] += eint[c * b.ppc + k];
                tr[k / 4] += (v[c * b.ppc + k] - bulk[c]).normSquared();
            }
        for (auto& z : b.moments()) {
            double mass = 116 * preset::He.mass / m.m1;
            tg += m.m1 * (z.mono_v2 - z.mono_v.normSquared() / mass) / (3 * kBoltzmann * 115);
        }
    }
    tg /= ns * b.cells;
    std::printf("Stage2 T_eq=%.5f He=%.5f\n", teq, tg);
    CHECK_THAT(tg, Catch::Matchers::WithinRel(teq, .02));
    for (int k = 0; k < 3; ++k) {
        int n = sizes[k * 4];
        t[k] /= ns * b.cells * 4 * .5 * kBoltzmann * zeta(n);
        // Conditioning on each box's conserved momentum removes m_i/M
        // of each particle's translational variance.
        double total = 4 * (2 + 10 + 100) + 116 * preset::He.mass / m.m1;
        tr[k] *= n * m.m1 / (ns * b.cells * 4 * 3 * kBoltzmann * (1 - n / total));
        std::printf("Ar%d Tint=%.6g ratio=%.6f Ttr=%.6g ratio=%.6f\n", n, t[k], t[k] / teq, tr[k],
                    tr[k] / teq);
        CHECK_THAT(tr[k], Catch::Matchers::WithinRel(teq, .02));
        CHECK_THAT(t[k], Catch::Matchers::WithinRel(teq, .02));
    }
}

TEST_CASE("Stage2 He density sweep at fixed Ar density", "[cluster][stage2][stage2-2b]") {
    ClusterPhysicsModel m;
    m.max_size = 2;
    m.nucleation_kernel =
        GENERATE(NucleationKernel::Cutoff, NucleationKernel::Regularized, NucleationKernel::Tce);
    std::printf("Stage2 He kernel=%d\n", int(m.nucleation_kernel));
    constexpr double t = 80, ar = 2.e25;
    const int na = 128;
    std::vector<double> sweep;
    for (int he : {32, 80, 160}) {
        double rho = ar * (na + he) / na;
        Boxes b(m, 1024, na + he, rho, t, .06 / (rho * m.mean11(t)), 874 + he, {}, 0, 2, 0,
                helium(m), he);
        b.run(400);
        constexpr int ns = 400;
        for (int j = 0; j < ns; ++j) {
            b.run(6);
            b.ws.measure(b.off, b.cells, true, nullptr, nullptr, b.p);
        }
        double dim = 0, mon = 0;
        for (auto& row : read(b.ws.samples, b.cells)) {
            dim += row.sums.clusters;
            mon += row.sums.mon;
        }
        double measured = dim * b.cells * ns * na / (mon * mon * ar);
        sweep.push_back(measured);
        std::printf("Stage2 He=%.3g Ar=%.3g K_eq=%.7g ratio=%.6g dimers=%.0f\n", rho - ar, ar,
                    measured, measured / m.keq(t), dim);
        CHECK_THAT(measured, Catch::Matchers::WithinRel(m.keq(t), .05));
    }
    auto [lo, hi] = std::minmax_element(sweep.begin(), sweep.end());
    CHECK(*hi / *lo < 1.05);
}

namespace {
// Homogeneous thermostatted ensemble. Only monomer peculiar velocities
// are rescaled. No cluster population or internal energy is prescribed.
void hold_temperature(Boxes& b, double t, double* acc) {
    int n = b.size();
    b.ws.bath_state(n, acc, nullptr);
    auto v = read(acc, 5);
    Velocity cm{v[1] / v[0], v[2] / v[0], v[3] / v[0]};
    double temp = b.ws.model.m1 * (v[4] / v[0] - cm.normSquared()) / (3 * kBoltzmann);
    b.ws.bath_scale(b.p, n, cm, sqrt(t / temp), nullptr);
}

std::array<double, 5> population(Boxes& b) {
    std::array<double, 5> counts{};
    for (int n : read(b.ws.cur.csize, b.size()))
        if (n >= 1 && n <= 4) ++counts[n];
    return counts;
}
} // namespace

TEST_CASE("Stage2 Bykov equilibrium chain", "[cluster][stage2][stage2-kc]") {
    ClusterPhysicsModel m = bykov_model();
    m.max_size = 4;
    m.coalescence = false;
    constexpr double rho = 2.e26, t = 45;
    Boxes b(m, 1024, 256, rho, t, .02 / (rho * m.mean11(t)), 12193);
    DeviceMemoryPool aux(2048);
    auto acc = aux.allocate<double>(5);
    std::array<double, 5> density{};
    constexpr int ns = 400;
    for (int i = -200; i < ns; ++i) {
        b.run(10);
        hold_temperature(b, t, acc);
        if (i < 0) continue;
        auto count = population(b);
        for (int g = 1; g <= 4; ++g)
            density[g] += count[g] * rho / (b.cells * b.ppc * ns);
    }
    for (int g = 2; g <= 4; ++g) {
        double kc = density[1] * density[g - 1] / density[g];
        double expected = m.kc(g, t, g > 2);
        std::printf("Stage2 g=%d T=%g prev=%.5g n=%.5g K_C=%.6g target=%.6g ratio=%.6f\n", g, t,
                    density[g - 1], density[g], kc, expected, kc / expected);
        CHECK(std::abs(kc / expected - 1) < .15);
    }
}

TEST_CASE("Stage2 Bykov growth after a quench", "[cluster][stage2][stage2-quench]") {
    constexpr double t = 15., rho = 5.e26;
    double fraction[2][5]{};
    for (int run = 0; run < 2; ++run) {
        ClusterPhysicsModel m = bykov_model();
        m.three_body_max_size = run ? 8 : 2;
        m.coalescence = false;
        Boxes b(m, 2048, 128, rho, t, .01 / (rho * m.mean11(t)), 14159);
        DeviceMemoryPool aux(2048);
        auto acc = aux.allocate<double>(5);
        for (int i = 0; i < 250; ++i) {
            b.run(1);
            hold_temperature(b, t, acc);
        }
        auto count = population(b);
        for (int g = 1; g <= 4; ++g)
            fraction[run][g] = count[g] / (b.cells * b.ppc);
        std::printf("Stage2 gmax=%d T=%g n=%g N1=%.0f N2=%.0f N3=%.0f N4=%.0f\n",
                    m.three_body_max_size, t, rho, count[1], count[2], count[3], count[4]);
    }
    for (int g : {3, 4}) {
        std::printf("Stage2 %d-mer relative abundance=%.5g\n", g, fraction[1][g] / fraction[0][g]);
        CHECK(fraction[1][g] > 1.5 * fraction[0][g]);
    }
}

TEST_CASE("Stage2 axisymmetric Ar-He jet at matched Ar pressure",
          "[cluster][stage2][axisymmetric][stage2-jet]") {
    // Same geometry, Ar partial density, inlet T and axial drift. Discard
    // startup and compare x/D in [1, 3), r/D < .15 in the second window.
    double speed[2]{}, temp[2]{};
    for (int mix : {0, 1}) {
        auto spec = jet_fixture::case4();
        spec["domain"] = YAML::Load("{hi: [0.001544, 0.000772, 1.e-5], cells: [80,40,1]}");
        spec["cluster"] = YAML::Load("{nucleation_kernel: cutoff}");
        auto gas = spec["gas"];
        gas["species"] = YAML::Load("[{name: Ar, mass: 6.6335e-26, frac: 1}]");
        if (mix) gas["species"].push_back(YAML::Load("{name: He, frac: 1}"));
        gas["fn"] = 5.987838111149166e10 * (1 + mix);
        gas["n0"] = 3.265474842824777e24 * (1 + mix);
        spec["boundaries"]["x-"]["n_in"] = 2.12098812697894e24 * (1 + mix);
        auto run = spec["run"];
        run["steps"] = 5000;
        run["diag_every"] = run["output_every"] = 2500;
        run["sample_every"] = 5;
        run["max_particles"] = 160000;
        auto data = jet_fixture::run_jet(spec);
        REQUIRE(data.contains("n_carrier") == bool(mix));
        double he = 0;
        bool valid = true;
        for (int i = 0; i < 3200; ++i) {
            double n = data.at("number_density")[i];
            double carrier = mix ? data.at("n_carrier")[i] : 0.;
            double mon = data.at("n_mon")[i], clu = data.at("n_clu")[i];
            double atoms = data.at("n_atom")[i], bound = atoms - mon;
            valid &= carrier >= 0 && std::abs(n - mon - clu - carrier) <= 1e-13 * n;
            valid &= std::abs(data.at("g")[i] * atoms - bound) <= 1e-13 * atoms;
            valid &= std::abs(data.at("N_ave")[i] * clu - bound) <= 1e-13 * atoms;
            valid &= std::abs(data.at("rayleigh_m2")[i] - data.at("rayleigh_clu_m2")[i] - mon) <=
                     1e-13 * atoms;
            if (i / 80 < 3 && i % 80 >= 20 && i % 80 < 60) {
                speed[mix] += data.at("velocity")[3 * i] / 120;
                temp[mix] += data.at("T_gas")[i] / 120;
                he += carrier / 120;
            }
        }
        CHECK(valid);
        if (mix) CHECK(he > 0);
        std::printf("Stage2 jet mix=%d u=%.5f T=%.5f n_He=%.6g\n", mix, speed[mix], temp[mix], he);
    }
    CHECK(speed[1] > 1.1 * speed[0]);
    CHECK(temp[1] < .95 * temp[0]);
}

TEST_CASE("Stage2 Bykov tables and kinetic constants", "[cluster][stage2][cluster-smoke]") {
    auto m = bykov_model();
    using Catch::Matchers::WithinRel;
    const double solid[] = {1.98, 3.96, 5.94, 6.08, 6.89, 7.50, 6.36,
                            8.28, 8.25, 8.27, 9.86, 12.2, 10.4, 10.5};
    const double ps[] = {.06, .075, .10, .16, .30, .50, .67, .75, .80, .833, .857, .876, .891, .90};
    double total = 0;
    for (int g = 2; g <= 100; ++g) {
        double e =
            g <= 15 ? solid[g - 2] * 1.e-21
                    : 12.79e-21 - (g == 19 ? 0. : 10.81e-21 * (pow(g - 1., .6) - pow(g - 2., .6)));
        total += e;
        CHECK_THAT(m.bind(g) / total, WithinRel(1., 2.e-15));
        CHECK_THAT(m.removal(g) / e, WithinRel(1., 5.e-14));
        CHECK_THAT(m.release(g - 1, 1) / e, WithinRel(1., 5.e-14));
        CHECK(m.stick(g, 0) == (g < 8 ? 0. : g <= 15 ? ps[g - 2] : .90));
        CHECK(bykov::sticking(g) == (g <= 15 ? ps[g - 2] : .90));
        CHECK(m.radius(g) == m.r0 * std::cbrt(double(g)) + m.r_offset);
    }
    CHECK(m.radius(1) == .5 * m.d_ref);
    CHECK(bykov::melting(12) == 20.);
    CHECK(bykov::melting(13) == 35.);
    CHECK_THAT(bykov::melting(100), WithinRel(41.003, 1.e-14));
    const double threshold = .5 * zeta(13) * kBoltzmann * 35.;
    CHECK_FALSE(m.liquid(13, .99 * threshold));
    CHECK(m.liquid(13, 1.01 * threshold));
    CHECK(m.evap_rate(8, 1.e-19) == 0.);
    CHECK(m.evap_rate(13, m.removal(13) * .99) == 0.);
    double hot = 2 * m.removal(13);
    double rate = m.evap_rate(13, hot);
    m.phase_state = false;
    CHECK(m.evap_rate(13, hot) < rate);
    CHECK_THAT(m.kc(2, 80, false) / 3.827e27, WithinRel(1., .001));
    CHECK_THAT(m.kc(3, 80, true) / 3.446e28, WithinRel(1., .001));
    CHECK_THAT(m.kc(4, 80, true) / 7.529e27, WithinRel(1., .001));
    CHECK(m.kappa(2) == 1.);
    double ratio = (m.radius(1) + m.radius(2)) / (2 * m.radius(2));
    CHECK_THAT(m.kappa(3), WithinRel(ratio * ratio * pow(4. / 3, -m.kr_b), 1.e-14));
}

TEST_CASE("Stage2 helium is the only possible spectator", "[cluster][stage2][cluster-smoke]") {
    for (double eff : {0., 1.}) {
        ClusterPhysicsModel m;
        m.max_size = 2;
        m.dimer_dissoc = m.heat_transfer = false;
        m.carrier_efficiency = eff;
        m.nucleation_kernel = NucleationKernel::Cutoff;
        auto gas = helium(m);
        Boxes b(m, 128, 3, 3.e26, 50, 1.e-11, 452, {}, 0, 2, 0, gas, 1);
        conservation(b, gas, 20);
        auto n = b.counters().nuc;
        if (eff)
            CHECK(n > 0);
        else
            CHECK(n == 0);
        CHECK(b.size() == 384 - n);
    }
}

TEST_CASE("Hot cell conserves atoms by species, momentum and generalized energy",
          "[cluster][hot-cell]") {
    // Non-divisible bin and candidate counts, interleaved sparse and dense
    // cluster tiers and a segregated carrier tail before permutation.
    std::vector<int> sizes(137, 2);
    for (int i = 0; i < 400; ++i) sizes.push_back(4 + i % 60);
    sizes.insert(sizes.end(), 9, 70);
    for (int setup : {0, 1, 2, 3}) {
        CAPTURE(setup);
        if (setup == 3) sizes.erase(sizes.begin(), sizes.begin() + 128); // sparse dimer bath
        auto m = setup ? bykov_model() : ClusterPhysicsModel{};
        m.three_body_max_size = setup ? 15 : 2;
        m.nucleation_kernel = setup == 1 ? NucleationKernel::Regularized
                                          : NucleationKernel::Cutoff;
        if (setup == 3) m.nucleation_kernel = NucleationKernel::Tce;
        m.Zc = 1;
        m.Ps0 = m.Pcoal = .6;
        auto gas = setup ? helium(m) : GasMixture{};
        Boxes b(m, 1, 8209, 8.e25, 75, 3.e-12, 7841, sizes, 55, 3, 0, gas, setup ? 1777 : 0);
        conservation(b, gas, 12);
        int slices = 0;
        b.ws.size(b.off, 1, nullptr, &slices);
        REQUIRE(slices > 1);
        auto a = b.counters();
        CHECK(a.attempts >= a.collisions);
        CHECK(a.nuc > 0);
        CHECK(a.stick > 0);
        CHECK(a.heat > 0);
        CHECK(a.diss > 0);
        CHECK(a.evap > 0);
        CHECK(a.coal > 0);
        auto z = read(b.ws.samples, 1).front();
        CHECK(z.nuc == a.nuc);
        CHECK(z.stick == a.stick);
        CHECK(z.evap == a.evap);
        CHECK(z.coal == a.coal);
        CHECK(z.collisions == a.collisions);
    }
}

TEST_CASE("Hot-cell split and unsplit ensembles agree", "[cluster][hot-stat]") {
    constexpr int seeds = 32, cells = 64, n = 2048;
    constexpr double rho = 1.e26, temp = 80;
    using Point = std::array<double, 5>;
    using Curve = std::array<Point, 3>;
    // Matched initial Maxwell samples and independent per-cell streams.
    // Sample the transient twice, and K_eq from a separate reversible
    // dimer bath after equilibration (no irreversible growth channels).
    auto run = [&](unsigned seed, bool split) {
        ClusterPhysicsModel m;
        m.nucleation_kernel = NucleationKernel::Regularized;
        m.Ps0 = m.Pcoal = .4;
        std::vector<int> sizes;
        for (int g : {2, 3, 5, 8, 17}) sizes.insert(sizes.end(), 20, g);
        double dt = .04 / (rho * m.mean11(temp));
        Curve curve{};
        Boxes b(m, cells, n, rho, temp, dt, seed, sizes, 35);
        b.ws.split_hot = split;
        for (int sample = 0; sample < 2; ++sample) {
            b.run(sample ? 32 : 8);
            double atoms = 0, mon = 0, clu = 0, thermal = 0, e = 0, dof = 0;
            for (auto& z : b.moments()) {
                atoms += z.atoms;
                mon += z.mon;
                clu += z.clusters;
                thermal += z.mono_v2 - z.mono_v.normSquared() / z.mon;
                e += z.internal;
                dof += z.dof;
            }
            curve[sample] = {(atoms - mon) / atoms, (atoms - mon) / clu,
                             m.m1 * thermal / (3 * kBoltzmann * (mon - cells)),
                             2 * e / (dof * kBoltzmann), 0};
        }
        m.max_size = 2;
        m.coalescence = m.sticking = false;
        Boxes d(m, cells, n, rho, temp, dt, seed, std::vector<int>(28, 2), 30);
        d.ws.split_hot = split;
        d.run(120);
        constexpr int samples = 32;
        for (int i = 0; i < samples; ++i) {
            d.run(4);
            d.ws.measure(d.off, cells, true, nullptr);
        }
        double dim = 0, mon = 0;
        for (auto& a : read(d.ws.samples, cells)) {
            dim += a.sums.clusters;
            mon += a.sums.mon;
        }
        curve[2][4] = dim * cells * samples * n / (mon * mon * rho);
        return curve;
    };
    Curve ref{}, diff{}, square{};
    for (unsigned seed = 1; seed <= seeds; ++seed) {
        auto a = run(seed, false), b = run(seed, true);
        for (int t = 0; t < 3; ++t)
            for (int k = 0; k < 5; ++k) {
                double delta = b[t][k] - a[t][k];
                ref[t][k] += a[t][k];
                diff[t][k] += delta;
                square[t][k] += delta * delta;
            }
    }
    for (int t = 0; t < 3; ++t)
        for (int k = 0; k < 5; ++k) {
            if ((k == 4) != (t == 2)) continue;
            double mean = ref[t][k] / seeds, delta = diff[t][k] / seeds;
            double se = sqrt((square[t][k] / seeds - delta * delta) / (seeds - 1));
            CAPTURE(t, k, mean, delta, se);
            constexpr const char* names[] = {"g", "N_ave", "T_gas", "T_clu", "K_eq"};
            constexpr const char* when[] = {"step 8", "step 40", "equilibrium"};
            std::printf("hot %s %s ref=%.9g split=%.9g rel=%.5g z=%.6g\n", when[t], names[k],
                        mean, mean + delta, delta / mean, delta / se);
            CHECK(std::abs(delta) < .02 * mean);
            CHECK(std::abs(delta) < 2 * se);
        }
}
