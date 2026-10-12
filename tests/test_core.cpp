// tests/test_core.cpp — host-only unit tests: types, helpers, species.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <array>
#include <cmath>

#include "core/types.hpp"
#include "gas/species.hpp"
#include "bc/boundary.hpp"
#include "particle/particle.hpp"
#include "mesh/structured_grid.hpp"

using namespace dsmc;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

TEST_CASE("Vec arithmetic", "[core]") {
    Vec<Real,3> a{1,2,3}, b{4,5,6};
    const auto s = a + b;
    REQUIRE_THAT(s[0], WithinAbs(5.0, 1e-12));
    REQUIRE_THAT(s[2], WithinAbs(9.0, 1e-12));
    REQUIRE_THAT(a.dot(b), WithinAbs(32.0, 1e-12));
    REQUIRE_THAT(a.norm2(), WithinAbs(14.0, 1e-12));
    a *= 2.0;
    REQUIRE_THAT(a[1], WithinAbs(4.0, 1e-12));
}

TEST_CASE("face id helpers", "[core]") {
    REQUIRE(face_axis(0) == 0); REQUIRE(face_axis(1) == 0);
    REQUIRE(face_axis(2) == 1); REQUIRE(face_axis(5) == 2);
    REQUIRE(face_side(0) == -1); REQUIRE(face_side(1) == +1);
    REQUIRE(face_id(1, -1) == 2); REQUIRE(face_id(2, +1) == 5);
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
    REQUIRE(flag_dead() == 0x01);
    REQUIRE(flag_sent(0,0) == 0x02);
    REQUIRE(flag_sent(0,1) == 0x04);
    REQUIRE(flag_sent(2,1) == (1u << 6));
    static_assert(sizeof(Particle) <= 80,
                  "wire format grew — check migration buffer math");
}

TEST_CASE("is_wall covers wall flavours only", "[core]") {
    REQUIRE(is_wall(BCKind::WallDiffuse));
    REQUIRE(is_wall(BCKind::WallSpecular));
    REQUIRE(is_wall(BCKind::WallMixed));
    REQUIRE_FALSE(is_wall(BCKind::Inlet));
    REQUIRE_FALSE(is_wall(BCKind::Periodic));
    REQUIRE_FALSE(is_wall(BCKind::Internal));
}

TEST_CASE("pair_params gives 2*m_r and mixed diameters", "[core]") {
    const auto a = preset::N2;
    const auto b = preset::O2;
    const auto p = pair_params(a, b);
    const Real mr = a.mass * b.mass / (a.mass + b.mass);
    REQUIRE_THAT(p.mass, WithinRel(2.0 * mr, 1e-12));
    REQUIRE_THAT(p.d_ref, WithinAbs(0.5 * (a.d_ref + b.d_ref), 1e-20));
    REQUIRE_THAT(p.omega, WithinAbs(0.5 * (a.omega + b.omega), 1e-12));
    // same-species pair -> p.mass == species mass
    const auto pp = pair_params(a, a);
    REQUIRE_THAT(pp.mass, WithinRel(a.mass, 1e-12));
}

TEST_CASE("GasTable::draw respects the cdf", "[core]") {
    SpeciesTable g{};
    g.sp[0] = preset::N2; g.sp[1] = preset::O2;
    g.n = 2; g.cdf = {0.78, 1.0};
    REQUIRE(g.draw(0.0f)  == 0);
    REQUIRE(g.draw(0.5f)  == 0);
    REQUIRE(g.draw(0.78f) == 1);
    REQUIRE(g.draw(0.99f) == 1);
}
