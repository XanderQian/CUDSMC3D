// tests/test_surf.cpp — analytic level-set geometry unit tests (host side).
//
// All surf:: helpers are DSMC_HD so they run identically on host; these
// tests pin the math before the GPU walk is exercised in test_gpu.cpp.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>

#include "core/types.hpp"
#include "surf/analytic_body.hpp"

using namespace dsmc;
using Catch::Matchers::WithinAbs;

namespace {

AnalyticBody make_body(SurfShape sh, const float c[3],
                       const float axes[3], const float quat[4] = nullptr) {
    AnalyticBody b{};
    b.shape = static_cast<std::uint8_t>(sh);
    for (int i = 0; i < 3; ++i) {
        b.center[i] = c[i];
        b.inv_axes2[i] = axes[i] > 0.f ? 1.f / (axes[i] * axes[i]) : 0.f;
        b.vel[i] = 0.f;
    }
    b.max_axis = 0.f;
    for (int i = 0; i < 3; ++i)
        if (axes[i] > 0.f) b.max_axis = std::max(b.max_axis, axes[i]);
    b.quat[0] = 1.f; b.quat[1] = b.quat[2] = b.quat[3] = 0.f;
    if (quat) for (int i = 0; i < 4; ++i) b.quat[i] = quat[i];
    b.T = 300.f; b.alpha = 0.f;
    return b;
}

} // namespace

TEST_CASE("level_set: sphere sign conventions", "[surf]") {
    const float c[3] = {1.f, 2.f, 3.f}, a[3] = {2.f, 2.f, 2.f};
    const auto b = make_body(SurfShape::Sphere, c, a);

    REQUIRE_THAT(surf::level_set(b, c), WithinAbs(-1.f, 1e-7));   // centre
    const float on[3] = {3.f, 2.f, 3.f};                          // +x pole
    REQUIRE_THAT(surf::level_set(b, on), WithinAbs(0.f, 1e-6));
    const float out[3] = {5.f, 2.f, 3.f};
    REQUIRE(surf::level_set(b, out) > 0.f);
    const float in[3] = {2.f, 2.f, 3.f};
    REQUIRE(surf::level_set(b, in) < 0.f);
}

TEST_CASE("level_set: circle ignores z (extruded)", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {1.f, 1.f, 0.f};
    const auto b = make_body(SurfShape::Circle, c, a);
    const float p1[3] = {0.5f, 0.f, 0.f};
    const float p2[3] = {0.5f, 0.f, 99.f};    // same x,y — same phi
    REQUIRE_THAT(surf::level_set(b, p2),
                 WithinAbs(surf::level_set(b, p1), 1e-7));
}

TEST_CASE("normal: sphere is radial", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {1.f, 1.f, 1.f};
    const auto b = make_body(SurfShape::Sphere, c, a);
    const float x[3] = {0.f, 0.f, 1.f};
    float n[3]; surf::normal(b, x, n);
    REQUIRE_THAT(n[0], WithinAbs(0.f, 1e-6));
    REQUIRE_THAT(n[1], WithinAbs(0.f, 1e-6));
    REQUIRE_THAT(n[2], WithinAbs(1.f, 1e-6));
}

TEST_CASE("normal: ellipsoid gradient direction", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {1.f, 2.f, 3.f};
    const auto b = make_body(SurfShape::Ellipsoid, c, a);
    // point on the +y pole -> normal +y
    const float pole[3] = {0.f, 2.f, 0.f};
    float n[3]; surf::normal(b, pole, n);
    REQUIRE_THAT(n[1], WithinAbs(1.f, 1e-6));
    // off-axis point: grad phi = (x/1, y/4, z/9); at (1,1,1):
    const float x[3] = {1.f, 1.f, 1.f};
    surf::normal(b, x, n);
    const float len = std::sqrt(1.f + 0.0625f + 1.f/81.f);
    REQUIRE_THAT(n[0], WithinAbs(1.f/len, 1e-5));
    REQUIRE_THAT(n[1], WithinAbs(0.25f/len, 1e-5));
}

TEST_CASE("project_to_surface maps interior points outward", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {3.f, 3.f, 3.f};
    const auto b = make_body(SurfShape::Sphere, c, a);
    const float in[3] = {1.f, 0.f, 0.f};
    float out[3]; surf::project_to_surface(b, in, out);
    REQUIRE_THAT(out[0], WithinAbs(3.f, 1e-5));
    // at the centre the fallback picks the +x pole
    float sp[3]; surf::project_to_surface(b, c, sp);
    REQUIRE_THAT(sp[0], WithinAbs(3.f, 1e-5));
}

TEST_CASE("ray_entry: sphere hit / miss / tangent / outgoing", "[surf]") {
    const float c[3] = {1.f, 2.f, 3.f}, a[3] = {2.f, 2.f, 2.f};
    const auto b = make_body(SurfShape::Sphere, c, a);
    const float tol = 1e-9f;

    const float x0[3] = {-2.f, 2.f, 3.f}, d[3] = {4.f, 0.f, 0.f};
    // enters at world x = -1 -> t = 0.25
    REQUIRE_THAT(surf::ray_entry(b, x0, d, tol), WithinAbs(0.25f, 1e-6));

    const float miss_d[3] = {0.f, 4.f, 0.f};                // parallel pass
    REQUIRE(surf::ray_entry(b, x0, miss_d, tol) > 1.f);

    const float tx[3] = {-2.f, 4.5f, 3.f};                  // |y-2| = 2.5 > r
    const float td[3] = {4.f, 0.f, 0.f};
    REQUIRE(surf::ray_entry(b, tx, td, tol) > 1.f);

    const float on[3] = {-1.f, 2.f, 3.f};                   // on surface
    const float away[3] = {-4.f, 0.f, 0.f};                 // moving outward
    REQUIRE(surf::ray_entry(b, on, away, tol) > 1.f);
}

TEST_CASE("ray_entry: ellipsoid and rotated axes", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {1.f, 4.f, 1.f};
    const auto b = make_body(SurfShape::Ellipsoid, c, a);
    const float tol = 1e-9f;

    // approaching +x along the short axis: entry at x = -1
    const float x0[3] = {-4.f, 0.f, 0.f}, d[3] = {4.f, 0.f, 0.f};
    REQUIRE_THAT(surf::ray_entry(b, x0, d, tol), WithinAbs(0.75f, 1e-6));

    // same ray, +y approach: entry at y = -4 (long axis)
    const float y0[3] = {0.f, -8.f, 0.f}, dy[3] = {0.f, 8.f, 0.f};
    REQUIRE_THAT(surf::ray_entry(b, y0, dy, tol),
                 WithinAbs(0.5f, 1e-6));

    // rotate 90 deg about z -> the long axis now lies along x
    const float s45 = std::sqrt(0.5f);
    const float q[4] = {s45, 0.f, 0.f, s45};
    const auto br = make_body(SurfShape::Ellipsoid, c, a, q);
    // x0 = (-4,0,0) sits ON the rotated surface; inward t=0 is rejected
    REQUIRE(surf::ray_entry(br, x0, d, tol) > 1.f);
    const float x1[3] = {-8.f, 0.f, 0.f}, d1[3] = {8.f, 0.f, 0.f};
    REQUIRE_THAT(surf::ray_entry(br, x1, d1, tol),
                 WithinAbs(0.5f, 1e-6));
}

TEST_CASE("ray_entry: ellipse is z-extruded", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {2.f, 1.f, 0.f};
    const auto b = make_body(SurfShape::Ellipse, c, a);
    // approach from any z — z does not enter the quadric
    const float x0[3] = {0.f, -4.f, 7.f}, d[3] = {0.f, 4.f, 0.f};
    REQUIRE_THAT(surf::ray_entry(b, x0, d, 1e-9f),
                 WithinAbs(0.75f, 1e-6));
}
