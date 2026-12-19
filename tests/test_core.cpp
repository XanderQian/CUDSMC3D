// tests/test_core.cpp — host-only unit tests: types, helpers, species.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <array>
#include <cmath>

#include "numerics/PrecisionTypes.hpp"
#include "kinetics/GasSpecies.hpp"
#include "boundaries/DomainBoundaries.hpp"
#include "particles/SimulationParticle.hpp"
#include "mesh/CartesianBlock.hpp"
#include "turbulence/SpectralForcing.hpp"

using namespace dsmc;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Vec arithmetic", "[core]") {
    math::Vector<Real,3> a{1,2,3}, b{4,5,6};
    const auto s = a + b;
    REQUIRE_THAT(s[0], WithinAbs(5.0, 1e-12));
    REQUIRE_THAT(s[2], WithinAbs(9.0, 1e-12));
    REQUIRE_THAT(a.dot(b), WithinAbs(32.0, 1e-12));
    REQUIRE_THAT(a.normSquared(), WithinAbs(14.0, 1e-12));
    a *= 2.0;
    REQUIRE_THAT(a[1], WithinAbs(4.0, 1e-12));
}

TEST_CASE("face id helpers", "[core]") {
    REQUIRE(faceAxis(0) == 0); REQUIRE(faceAxis(1) == 0);
    REQUIRE(faceAxis(2) == 1); REQUIRE(faceAxis(5) == 2);
    REQUIRE(faceSide(0) == -1); REQUIRE(faceSide(1) == +1);
    REQUIRE(faceIndex(1, -1) == 2); REQUIRE(faceIndex(2, +1) == 5);
}

TEST_CASE("linear_index is x-fastest row-major", "[core]") {
    const std::array<Index,3> ext{4, 5, 6};
    REQUIRE(linear_index({0,0,0}, ext) == 0);
    REQUIRE(linear_index({1,0,0}, ext) == 1);
    REQUIRE(linear_index({0,1,0}, ext) == 4);
    REQUIRE(linear_index({0,0,1}, ext) == 20);
    REQUIRE(linear_index({3,4,5}, ext) == 4*5*6 - 1);
}

TEST_CASE("particle flags", "[core]") {
    REQUIRE(deadFlag() == 0x01);
    REQUIRE(sentFlag(0,0) == 0x02);
    REQUIRE(sentFlag(0,1) == 0x04);
    REQUIRE(sentFlag(2,1) == (1u << 6));
    static_assert(sizeof(SimulationParticle) <= 80,
                  "wire format grew — check migration buffer math");
}

TEST_CASE("is_wall covers wall flavours only", "[core]") {
    REQUIRE(is_wall(BoundaryKind::WallDiffuse));
    REQUIRE(is_wall(BoundaryKind::WallSpecular));
    REQUIRE(is_wall(BoundaryKind::WallMixed));
    REQUIRE_FALSE(is_wall(BoundaryKind::Inlet));
    REQUIRE_FALSE(is_wall(BoundaryKind::Periodic));
    REQUIRE_FALSE(is_wall(BoundaryKind::Internal));
}

TEST_CASE("pair_params gives 2*m_r and mixed diameters", "[core]") {
    const auto a = preset::N2;
    const auto b = preset::O2;
    const auto p = pairParameters(a, b);
    const Real mr = a.mass * b.mass / (a.mass + b.mass);
    REQUIRE_THAT(p.mass, WithinRel(2.0 * mr, 1e-12));
    REQUIRE_THAT(p.d_ref, WithinAbs(0.5 * (a.d_ref + b.d_ref), 1e-20));
    REQUIRE_THAT(p.omega, WithinAbs(0.5 * (a.omega + b.omega), 1e-12));
    // same-species pair -> p.mass == species mass
    const auto pp = pairParameters(a, a);
    REQUIRE_THAT(pp.mass, WithinRel(a.mass, 1e-12));
}

TEST_CASE("GasTable::draw respects the cdf", "[core]") {
    GasMixture g{};
    g.sp[0] = preset::N2; g.sp[1] = preset::O2;
    g.n = 2; g.cdf = {0.78, 1.0};
    REQUIRE(g.draw(0.0f)  == 0);
    REQUIRE(g.draw(0.5f)  == 0);
    REQUIRE(g.draw(0.78f) == 1);
    REQUIRE(g.draw(0.99f) == 1);
}

TEST_CASE("fc::envelope gates, ramps and resets", "[fc]") {
    // window [100,300), ramp 50
    CHECK(fc::envelope( 99, 100, 300, 50) == 0.0);
    CHECK(fc::envelope(300, 100, 300, 50) == 0.0);
    CHECK(fc::envelope(500, 100, 300, 50) == 0.0);
    CHECK_THAT(fc::envelope(100, 100, 300, 50), WithinAbs(0.02, 1e-12));
    CHECK_THAT(fc::envelope(149, 100, 300, 50), WithinAbs(1.0, 1e-12));
    CHECK_THAT(fc::envelope(200, 100, 300, 50), WithinAbs(1.0, 1e-12));
    CHECK_THAT(fc::envelope(250, 100, 300, 50), WithinAbs(1.0, 1e-12));
    CHECK_THAT(fc::envelope(299, 100, 300, 50), WithinAbs(0.02, 1e-12));
    // open-ended (t1=-1) and sharp (ramp=0)
    CHECK(fc::envelope(  5, 100, -1, 0) == 0.0);
    CHECK(fc::envelope(1 << 20, 100, -1, 0) == 1.0);
    CHECK(fc::envelope(100, 100, 300, 0) == 1.0);
    CHECK(fc::envelope(299, 100, 300, 0) == 1.0);
    CHECK(fc::envelope(0, 0, -1, 0) == 1.0);
}

TEST_CASE("fc::build_modes appends a deterministic streak mode", "[fc]") {
    CartesianBlock g{};
    for (int d = 0; d < 3; ++d) {
        g.glo[d] = 0.0;
        g.ghi[d] = (d == 0) ? 4e-3 : 2e-3;
        // local partition along x must NOT change the wave table
        g.lo[d] = g.glo[d]; g.hi[d] = g.ghi[d];
    }
    g.lo[0] = 1e-3; g.hi[0] = 2e-3;
    const int stripes = 4, nmodes = 8;
    const auto modes = fc::build_modes(g, 1.0, 2.0, 0.0, nmodes, 42,
                                       stripes);
    REQUIRE(modes.size() == nmodes + 1);
    const auto& s = modes.back();
    CHECK_THAT(s.k[0], WithinAbs(0.0, 1e-9));
    CHECK_THAT(s.k[1], WithinAbs(0.0, 1e-9));
    CHECK_THAT(s.k[2], WithinAbs(stripes * 2.0 * M_PI / 2e-3, 1e-3));
    CHECK_THAT(s.e[0], WithinAbs(1.0, 1e-9));
    CHECK_THAT(s.e[1], WithinAbs(0.0, 1e-9));
    CHECK_THAT(s.e[2], WithinAbs(0.0, 1e-9));
    CHECK_THAT(s.phi, WithinAbs(0.0, 1e-9));
    // chi=0 => every mode solenoidal incl. the streak mode
    for (const auto& m : modes) {
        const double edotk =
            m.e[0]*m.k[0] + m.e[1]*m.k[1] + m.e[2]*m.k[2];
        CHECK_THAT(edotk, WithinAbs(0.0, 1e-4));
    }
    // same call on a different local partition -> identical table
    g.lo[0] = 3e-3; g.hi[0] = 4e-3;
    const auto modes2 = fc::build_modes(g, 1.0, 2.0, 0.0, nmodes, 42,
                                        stripes);
    REQUIRE(modes2.size() == modes.size());
    for (std::size_t i = 0; i < modes.size(); ++i)
        for (int d = 0; d < 3; ++d) {
            CHECK(modes2[i].k[d] == modes[i].k[d]);
            CHECK(modes2[i].e[d] == modes[i].e[d]);
        }
}
