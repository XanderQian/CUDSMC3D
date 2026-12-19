// tests/test_surf.cpp — analytic level-set geometry unit tests (host side).
//
// All surf:: helpers are DSMC_HD so they run identically on host; these
// tests pin the math before the GPU walk is exercised in test_gpu.cpp.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>

#include "numerics/PrecisionTypes.hpp"
#include "geometry/ImmersedBody.hpp"
#include "geometry/TriangulatedSurface.hpp"

using namespace dsmc;
using Catch::Matchers::WithinAbs;

namespace {

ImmersedBody make_body(SurfaceShape sh, const float c[3],
                       const float axes[3], const float quat[4] = nullptr) {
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
    b.quat[0] = 1.f; b.quat[1] = b.quat[2] = b.quat[3] = 0.f;
    if (quat) for (int i = 0; i < 4; ++i) b.quat[i] = quat[i];
    b.T = 300.f; b.alpha = 0.f;
    return b;
}

} // namespace

TEST_CASE("level_set: sphere sign conventions", "[surf]") {
    const float c[3] = {1.f, 2.f, 3.f}, a[3] = {2.f, 2.f, 2.f};
    const auto b = make_body(SurfaceShape::Sphere, c, a);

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
    const auto b = make_body(SurfaceShape::Circle, c, a);
    const float p1[3] = {0.5f, 0.f, 0.f};
    const float p2[3] = {0.5f, 0.f, 99.f};    // same x,y — same phi
    REQUIRE_THAT(surf::level_set(b, p2),
                 WithinAbs(surf::level_set(b, p1), 1e-7));
}

TEST_CASE("normal: sphere is radial", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {1.f, 1.f, 1.f};
    const auto b = make_body(SurfaceShape::Sphere, c, a);
    const float x[3] = {0.f, 0.f, 1.f};
    float n[3]; surf::normal(b, x, n);
    REQUIRE_THAT(n[0], WithinAbs(0.f, 1e-6));
    REQUIRE_THAT(n[1], WithinAbs(0.f, 1e-6));
    REQUIRE_THAT(n[2], WithinAbs(1.f, 1e-6));
}

TEST_CASE("normal: ellipsoid gradient direction", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {1.f, 2.f, 3.f};
    const auto b = make_body(SurfaceShape::Ellipsoid, c, a);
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
    const auto b = make_body(SurfaceShape::Sphere, c, a);
    const float in[3] = {1.f, 0.f, 0.f};
    float out[3]; surf::project_to_surface(b, in, out);
    REQUIRE_THAT(out[0], WithinAbs(3.f, 1e-5));
    // at the centre the fallback picks the +x pole
    float sp[3]; surf::project_to_surface(b, c, sp);
    REQUIRE_THAT(sp[0], WithinAbs(3.f, 1e-5));
}

TEST_CASE("ray_entry: sphere hit / miss / tangent / outgoing", "[surf]") {
    const float c[3] = {1.f, 2.f, 3.f}, a[3] = {2.f, 2.f, 2.f};
    const auto b = make_body(SurfaceShape::Sphere, c, a);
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
    const auto b = make_body(SurfaceShape::Ellipsoid, c, a);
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
    const auto br = make_body(SurfaceShape::Ellipsoid, c, a, q);
    // x0 = (-4,0,0) sits ON the rotated surface; inward t=0 is rejected
    REQUIRE(surf::ray_entry(br, x0, d, tol) > 1.f);
    const float x1[3] = {-8.f, 0.f, 0.f}, d1[3] = {8.f, 0.f, 0.f};
    REQUIRE_THAT(surf::ray_entry(br, x1, d1, tol),
                 WithinAbs(0.5f, 1e-6));
}

TEST_CASE("ray_entry: ellipse is z-extruded", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {2.f, 1.f, 0.f};
    const auto b = make_body(SurfaceShape::Ellipse, c, a);
    // approach from any z — z does not enter the quadric
    const float x0[3] = {0.f, -4.f, 7.f}, d[3] = {0.f, 4.f, 0.f};
    REQUIRE_THAT(surf::ray_entry(b, x0, d, 1e-9f),
                 WithinAbs(0.75f, 1e-6));
}

TEST_CASE("surf::at translates the centre by vel*tau", "[surf]") {
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    auto b = make_body(SurfaceShape::Sphere, c, a);
    b.vel[0] = 100.f; b.vel[1] = -50.f;
    const auto bb = surf::at(b, 2e-3f);
    REQUIRE_THAT(bb.center[0], WithinAbs(0.7f, 1e-7));
    REQUIRE_THAT(bb.center[1], WithinAbs(0.4f, 1e-7));
    REQUIRE_THAT(bb.center[2], WithinAbs(0.5f, 1e-7));
    // anchor unchanged on the source body
    REQUIRE_THAT(b.center[0], WithinAbs(0.5f, 1e-7));
}

TEST_CASE("advance_quat: 90 deg about z maps body x to world y", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {2.f, 1.f, 1.f};
    auto b = make_body(SurfaceShape::Ellipsoid, c, a);
    b.omega[2] = 1.f;
    surf::advance_quat(b, 1.5707963267948966f);      // pi/2 rad about z
    // body x-axis now points along world +y: (0,2,0) is on the surface
    const float on[3]  = {0.f, 2.f, 0.f};
    const float off[3] = {2.f, 0.f, 0.f};
    REQUIRE_THAT(surf::level_set(b, on), WithinAbs(0.f, 1e-6));
    REQUIRE(surf::level_set(b, off) > 0.f);
}

TEST_CASE("wall_velocity: vcm + omega x lever", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {0.2f, 0.2f, 0.f};
    auto b = make_body(SurfaceShape::Circle, c, a);
    b.vel[0] = 10.f;
    b.omega[2] = 1000.f;                             // spin about z
    const float lever[3] = {0.2f, 0.f, 0.f};
    float vw[3];
    surf::wall_velocity(b, lever, vw);
    REQUIRE_THAT(vw[0], WithinAbs(10.f, 1e-6));
    REQUIRE_THAT(vw[1], WithinAbs(200.f, 1e-4));     // omega_z * r
    REQUIRE_THAT(vw[2], WithinAbs(0.f, 1e-6));
}

TEST_CASE("moving entry: sphere sweeps a stationary particle", "[surf]") {
    // kernel path: entry of the RELATIVE segment drel = seg - vel*t_rem
    // against the body at its segment-start centre.
    const float c[3] = {0.5f, 0.5f, 0.5f}, a[3] = {0.2f, 0.2f, 0.2f};
    auto b = make_body(SurfaceShape::Sphere, c, a);
    b.vel[1] = -500.f;                               // descending at 500 m/s
    const float t_rem = 1e-3f;
    const float x0[3]  = {0.5f, 0.2f, 0.5f};         // particle at rest
    const float seg[3] = {0.f, 0.f, 0.f};
    const float drel[3] = {seg[0]-b.vel[0]*t_rem,
                           seg[1]-b.vel[1]*t_rem,
                           seg[2]-b.vel[2]*t_rem};   // = (0, +0.5, 0)
    const auto bb = surf::at(b, 0.f);
    // |m + s*drel| = r: |0.3 - 0.5 s| = 0.2 -> s = 0.2 (entry), 1.0 (exit)
    REQUIRE_THAT(surf::ray_entry(bb, x0, drel, 1e-9f),
                 WithinAbs(0.2f, 1e-6));
    // static-body path unchanged: with vel=0 drel = seg
    b.vel[1] = 0.f;
    const float d2[3]   = {0.f,  0.5f, 0.f};             // toward the sphere
    const float miss[3] = {0.f, -0.5f, 0.f};             // receding from it
    REQUIRE_THAT(surf::ray_entry(bb, x0, d2, 1e-9f),
                 WithinAbs(0.2f, 1e-6));                 // approaches: same t
    REQUIRE(surf::ray_entry(bb, x0, miss, 1e-9f) > 1.f); // moving away
}

// ------------------------------------------------------ free dynamics -----

TEST_CASE("kick_body: linear impulse, DOF masks, inertia", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {0.1f, 0.1f, 0.1f};
    auto b = make_body(SurfaceShape::Sphere, c, a);
    b.mass = 2.f;
    b.inertia[0] = b.inertia[1] = b.inertia[2] = 4.f;
    b.free_t[0] = b.free_t[1] = b.free_t[2] = 1.f;
    b.free_r[0] = b.free_r[1] = b.free_r[2] = 1.f;

    const double imp[3] = {10.0, -4.0, 0.0};
    const double ang[3] = {0.0, 0.0, 8.0};
    surf::kick_body(b, imp, ang);
    REQUIRE_THAT(b.vel[0], WithinAbs(5.f, 1e-6));
    REQUIRE_THAT(b.vel[1], WithinAbs(-2.f, 1e-6));
    REQUIRE_THAT(b.vel[2], WithinAbs(0.f, 1e-6));
    REQUIRE_THAT(b.omega[2], WithinAbs(2.f, 1e-6));  // ang_z / I = 8/4

    // DOF masks: lock y translation and z rotation
    b.free_t[1] = 0.f; b.free_r[2] = 0.f;
    surf::kick_body(b, imp, ang);
    REQUIRE_THAT(b.vel[0], WithinAbs(10.f, 1e-6));
    REQUIRE_THAT(b.vel[1], WithinAbs(-2.f, 1e-6));   // unchanged (locked)
    REQUIRE_THAT(b.omega[2], WithinAbs(2.f, 1e-6));  // unchanged (locked)

    // mass <= 0 -> prescribed body, kick is a no-op
    auto fixed = make_body(SurfaceShape::Sphere, c, a);
    surf::kick_body(fixed, imp, ang);
    REQUIRE(fixed.vel[0] == 0.f);
    REQUIRE(fixed.omega[0] == 0.f);
}

TEST_CASE("kick_body: anisotropic inertia rotates into world frame", "[surf]") {
    const float c[3] = {0.f, 0.f, 0.f}, a[3] = {0.3f, 0.1f, 0.1f};
    auto b = make_body(SurfaceShape::Ellipsoid, c, a);
    b.mass = 1.f;
    b.inertia[0] = 1.f; b.inertia[1] = 10.f; b.inertia[2] = 10.f;
    b.free_r[0] = b.free_r[1] = b.free_r[2] = 1.f;
    // rotate the body 90 deg about z: body x -> world y
    b.quat[0] = std::cos(0.25f * 3.141592653589793f);
    b.quat[3] = std::sin(0.25f * 3.141592653589793f);
    // angular impulse along world +y = body +x -> omega uses I_x = 1
    const double imp[3] = {0, 0, 0}, ang[3] = {0.0, 5.0, 0.0};
    surf::kick_body(b, imp, ang);
    REQUIRE_THAT(b.omega[1], WithinAbs(5.f, 1e-5));  // 5 / I_x (rotated)
    REQUIRE_THAT(b.omega[0], WithinAbs(0.f, 1e-6));
    REQUIRE_THAT(b.omega[2], WithinAbs(0.f, 1e-6));
    // same impulse along world +x = body -y -> omega uses I_y = 10
    const double ang2[3] = {5.0, 0.0, 0.0};
    surf::kick_body(b, imp, ang2);
    REQUIRE_THAT(b.omega[0], WithinAbs(0.5f, 1e-5)); // 5 / I_y (rotated)
}

namespace {

/// Free solid sphere/circle with unit DOF masks and contact params.
ImmersedBody free_round(SurfaceShape sh, const float c[3], float r,
                        float m, float e, float mu) {
    const float ax[3] = {r, r, r};
    auto b = make_body(sh, c, ax);
    b.mass = m;
    const float I = sh == SurfaceShape::Circle ? 0.5f * m * r * r
                                            : 0.4f * m * r * r;
    b.inertia[0] = b.inertia[1] = b.inertia[2] = I;
    for (int i = 0; i < 3; ++i) { b.free_t[i] = 1.f; b.free_r[i] = 1.f; }
    b.rest = e; b.mu = mu;
    return b;
}

} // namespace

TEST_CASE("contacts: head-on elastic sphere-sphere swaps velocities", "[surf]") {
    const float cA[3] = {0, 0, 0}, cB[3] = {0.99f, 0, 0};
    auto A = free_round(SurfaceShape::Sphere, cA, 0.5f, 1.f, 1.f, 0.f);
    auto B = free_round(SurfaceShape::Sphere, cB, 0.5f, 1.f, 1.f, 0.f);
    A.vel[0] = 2.f;
    float n[3], depth, xc[3];
    REQUIRE(surf::contact_pair(A, B, n, depth, xc));
    CHECK_THAT(depth, WithinAbs(0.01f, 1e-5));
    CHECK_THAT(n[0], WithinAbs(1.f, 1e-6));
    surf::resolve_pair(A, B, n, depth, xc);
    CHECK_THAT(A.vel[0], WithinAbs(0.f, 1e-6));    // equal masses swap v
    CHECK_THAT(B.vel[0], WithinAbs(2.f, 1e-6));
    const float dist = B.center[0] - A.center[0];
    CHECK_THAT(dist, WithinAbs(1.f, 1e-5));        // de-penetrated
}

TEST_CASE("contacts: perfectly inelastic halves the approach speed", "[surf]") {
    const float cA[3] = {0, 0, 0}, cB[3] = {0.98f, 0, 0};
    auto A = free_round(SurfaceShape::Sphere, cA, 0.5f, 1.f, 0.f, 0.f);
    auto B = free_round(SurfaceShape::Sphere, cB, 0.5f, 1.f, 0.f, 0.f);
    A.vel[0] = 2.f;
    float n[3], depth, xc[3];
    REQUIRE(surf::contact_pair(A, B, n, depth, xc));
    surf::resolve_pair(A, B, n, depth, xc);
    CHECK_THAT(A.vel[0], WithinAbs(1.f, 1e-6));    // stuck together: u/2
    CHECK_THAT(B.vel[0], WithinAbs(1.f, 1e-6));
}

TEST_CASE("contacts: separating pair only de-penetrates", "[surf]") {
    const float cA[3] = {0, 0, 0}, cB[3] = {0.99f, 0, 0};
    auto A = free_round(SurfaceShape::Sphere, cA, 0.5f, 1.f, 1.f, 0.f);
    auto B = free_round(SurfaceShape::Sphere, cB, 0.5f, 1.f, 1.f, 0.f);
    A.vel[0] = -1.f;                               // moving apart
    float n[3], depth, xc[3];
    REQUIRE(surf::contact_pair(A, B, n, depth, xc));
    surf::resolve_pair(A, B, n, depth, xc);
    CHECK_THAT(A.vel[0], WithinAbs(-1.f, 1e-6));   // no impulse
    CHECK_THAT(B.vel[0], WithinAbs(0.f, 1e-6));
    CHECK_THAT(B.center[0] - A.center[0], WithinAbs(1.f, 1e-5));
}

TEST_CASE("contacts: static body is an immovable constraint", "[surf]") {
    const float cA[3] = {0, 0, 0}, cB[3] = {0.99f, 0, 0};
    auto A = free_round(SurfaceShape::Sphere, cA, 0.5f, 1.f, 1.f, 0.f);
    const float ax[3] = {0.5f, 0.5f, 0.5f};
    auto B = make_body(SurfaceShape::Sphere, cB, ax);
    B.rest = 1.f;                                  // prescribed wall
    A.vel[0] = 2.f;
    float n[3], depth, xc[3];
    REQUIRE(surf::contact_pair(A, B, n, depth, xc));
    surf::resolve_pair(A, B, n, depth, xc);
    CHECK_THAT(A.vel[0], WithinAbs(-2.f, 1e-6));   // full elastic bounce
    CHECK(B.center[0] == 0.99f);                   // static unmoved
    CHECK_THAT(A.center[0], WithinAbs(-0.01f, 1e-5));
}

TEST_CASE("contacts: circle pair measured in the xy plane", "[surf]") {
    const float cA[3] = {0, 0, 0}, cB[3] = {0.9f, 0, 5.f};
    auto A = free_round(SurfaceShape::Circle, cA, 0.5f, 1.f, 1.f, 0.f);
    auto B = free_round(SurfaceShape::Circle, cB, 0.5f, 1.f, 1.f, 0.f);
    float n[3], depth, xc[3];
    REQUIRE(surf::contact_pair(A, B, n, depth, xc));  // z offset ignored
    CHECK_THAT(depth, WithinAbs(0.1f, 1e-6));
    CHECK_THAT(n[0], WithinAbs(1.f, 1e-6));
    CHECK(n[2] == 0.f);
}

TEST_CASE("contacts: friction on a wall slide drives rolling", "[surf]") {
    const float c[3] = {0, 0.4f, 0};
    auto b = free_round(SurfaceShape::Sphere, c, 0.5f, 1.f, 0.9f, 1.f);
    b.vel[0] = 1.f;                                // sliding +x
    b.vel[1] = -1.f;                               // into the y=0 wall
    float n[3], depth, xc[3];
    REQUIRE(surf::contact_wall(b, 2, 0.f, 2.f, n, depth, xc));  // y-lo face
    CHECK_THAT(depth, WithinAbs(0.1f, 1e-6));
    surf::resolve_wall(b, 1, 0, 0.f, 2.f, n, depth, xc);
    CHECK_THAT(b.vel[1], WithinAbs(0.9f, 1e-5));   // bounced at e=0.9
    // slip = vx + (omega x lever)_x = vx + 0.5*omega_z driven to ~0
    const float slip = b.vel[0] + 0.5f * b.omega[2];
    CHECK_THAT(slip, WithinAbs(0.f, 0.02f));
    CHECK_THAT(b.vel[0], WithinAbs(1.f - 1.f / 3.5f, 0.02f));
    CHECK_THAT(b.center[1], WithinAbs(0.5f, 1e-6)); // clamped to r
}

TEST_CASE("contacts: circle ignores z walls (extruded)", "[surf]") {
    const float c[3] = {0, 0, 0.1f};
    auto b = free_round(SurfaceShape::Circle, c, 0.5f, 1.f, 1.f, 0.f);
    float n[3], depth, xc[3];
    CHECK_FALSE(surf::contact_wall(b, 4, 0.f, 1.f, n, depth, xc)); // z-lo
    CHECK(surf::contact_wall(b, 0, 0.f, 1.f, n, depth, xc));       // x-lo
}

TEST_CASE("contacts: periodic minimum-image pair collides across box seam",
          "[surf]") {
    // Box period L_x = 1.0: A at x = 0.05 moving -x, B at x = 0.95 moving +x,
    // both r = 0.10 -> minimum-image separation B - A = -0.10, depth = 0.10.
    const float cA[3] = {0.05f, 0.5f, 0.5f};
    const float cB[3] = {0.95f, 0.5f, 0.5f};
    auto A = free_round(SurfaceShape::Sphere, cA, 0.10f, 1.f, 1.f, 0.5f);
    auto B = free_round(SurfaceShape::Sphere, cB, 0.10f, 1.f, 1.f, 0.5f);
    A.vel[0] = -2.f; A.vel[1] =  1.f;
    B.vel[0] =  2.f; B.vel[1] = -1.f;

    float n[3], depth, xc[3];
    // Without periodic wrapping they appear 0.90 apart -> no hit
    CHECK_FALSE(surf::contact_pair(A, B, n, depth, xc));

    const float period[3] = {1.0f, 1.0f, 1.0f};
    REQUIRE(surf::contact_pair(A, B, n, depth, xc, period));
    CHECK_THAT(n[0],  WithinAbs(-1.f, 1e-6f));
    CHECK_THAT(depth, WithinAbs(0.10f, 1e-6f));

    surf::resolve_pair(A, B, n, depth, xc);
    CHECK_THAT(A.vel[0], WithinAbs( 2.f, 1e-5f));
    CHECK_THAT(B.vel[0], WithinAbs(-2.f, 1e-5f));
    // Equal spin from the tangential impulse, no spurious box-scale lever
    CHECK_THAT(A.omega[2], WithinAbs(B.omega[2], 1e-4f));
    CHECK(std::fabs(A.omega[2]) > 0.f);
    CHECK(std::fabs(A.omega[2]) < 50.f);
}

// ---------------------------------------------------------------- stl --

namespace {

/// Cube [-0.5, 0.5]^3 as a 12-triangle soup.  Winding is irrelevant (the
/// sign comes from +x ray parity, normals from the SDF gradient).
std::vector<float> cube_tris() {
    const float a = -0.5f, b = 0.5f;
    return {
        // x+ face
        b,a,a, b,b,a, b,b,b,   b,a,a, b,b,b, b,a,b,
        // x- face
        a,a,a, a,b,b, a,b,a,   a,a,a, a,a,b, a,b,b,
        // y+ face
        a,b,a, a,b,b, b,b,b,   a,b,a, b,b,b, b,b,a,
        // y- face
        a,a,a, b,a,a, b,a,b,   a,a,a, b,a,b, a,a,b,
        // z+ face
        a,a,b, b,a,b, b,b,b,   a,a,b, b,b,b, a,b,b,
        // z- face
        a,a,a, a,b,a, b,b,a,   a,a,a, b,b,a, b,a,a,
    };
}

/// Wire an AnalyticBody to host-side StlMesh arrays (DSMC_HD functions run
/// identically on host; the solver patches device pointers instead).
ImmersedBody stl_body(const surf::TriangulatedSurface& m, const float c[3]) {
    ImmersedBody b{};
    b.shape = static_cast<std::uint8_t>(SurfaceShape::Stl);
    for (int i = 0; i < 3; ++i) {
        b.center[i] = c[i];
        b.sdf_n[i]  = m.n[i];
        b.sdf_lo[i] = m.lo[i];
    }
    b.sdf_dx   = m.dx;
    b.sdf      = m.sdf.data();
    b.vox_off  = m.vox_off.data();
    b.vox_tris = m.vox_tris.data();
    b.tris     = m.tris.data();
    b.ntris    = m.ntris;
    b.max_axis = m.max_axis;
    b.quat[0]  = 1.f;
    b.T = 300.f; b.alpha = 0.f;
    return b;
}

} // namespace

TEST_CASE("stl: cube SDF node distances and parity sign", "[surf][stl]") {
    // dx=0.25 on a unit cube -> nodes at -0.75..0.75 step 0.25 (7 per axis)
    const auto m = surf::build_sdf(cube_tris(), 0.25f);
    REQUIRE(m.ntris == 12);
    CHECK(m.n[0] == 7);
    CHECK_THAT(m.lo[0], WithinAbs(-0.75f, 1e-6f));
    const float cin[3] = {0.f, 0.f, 0.f};
    const float face[3] = {0.5f, 0.f, 0.f};
    const float out[3] = {0.6f, 0.f, 0.f};
    const float corner[3] = {-0.75f, -0.75f, -0.75f};
    CHECK_THAT(m.level(cin),    WithinAbs(-0.5f, 1e-6f));       // inside
    CHECK_THAT(m.level(face),   WithinAbs(0.f, 1e-5f));         // on face
    CHECK_THAT(m.level(out),    WithinAbs(0.1f, 0.02f));        // outside
    CHECK_THAT(m.level(corner), WithinAbs(std::sqrt(3.f)*0.25f, 0.02f));
    CHECK(m.vox_off.back() > 0);                 // CSR lists non-empty
}

TEST_CASE("stl: level_set + normal dispatch on cube", "[surf][stl]") {
    const auto m = surf::build_sdf(cube_tris(), 0.25f);
    const float c[3] = {0.f, 0.f, 0.f};
    const auto b = stl_body(m, c);

    const float pin[3]  = {0.f, 0.f, 0.f};
    const float pout[3] = {0.9f, 0.f, 0.f};      // beyond the SDF box
    CHECK(surf::level_set(b, pin) < 0.f);
    CHECK(surf::level_set(b, pout) > 0.f);

    // inside, near +x face -> outward normal +x
    const float nearx[3] = {0.4f, 0.f, 0.f};
    float n[3]; surf::normal(b, nearx, n);
    CHECK_THAT(n[0], WithinAbs(1.f, 0.05f));
    CHECK_THAT(n[1], WithinAbs(0.f, 0.05f));
    CHECK_THAT(n[2], WithinAbs(0.f, 0.05f));

    // outside the box near +x -> gradient still points +x-ish
    const float farx[3] = {0.7f, 0.f, 0.f};
    surf::normal(b, farx, n);
    CHECK(n[0] > 0.9f);
}

TEST_CASE("stl: ray_entry hits the face, misses above the cube",
          "[surf][stl]") {
    const auto m = surf::build_sdf(cube_tris(), 0.25f);
    const float c[3] = {0.f, 0.f, 0.f};
    const auto b = stl_body(m, c);

    // from x=-1 to x=+0.5: enters the x- face at x=-0.5 -> t = 1/3
    const float o[3] = {-1.f, 0.f, 0.f}, d[3] = {1.5f, 0.f, 0.f};
    CHECK_THAT(surf::ray_entry(b, o, d, 1e-6f),
               WithinAbs(1.f/3.f, 0.02f));

    // parallel ray above the cube (y=0.6): inside the AABB band but no hit
    const float om[3] = {-1.f, 0.6f, 0.f};
    CHECK(surf::ray_entry(b, om, d, 1e-6f) > 1.f);

    // segment ending before the surface: no entry
    const float ds[3] = {0.3f, 0.f, 0.f};
    CHECK(surf::ray_entry(b, o, ds, 1e-6f) > 1.f);
}

TEST_CASE("stl: project_to_surface pushes an inside point to the face",
          "[surf][stl]") {
    const auto m = surf::build_sdf(cube_tris(), 0.25f);
    const float c[3] = {0.f, 0.f, 0.f};
    const auto b = stl_body(m, c);

    const float pin[3] = {0.2f, 0.f, 0.f};       // inside, closest to +x
    float out[3]; surf::project_to_surface(b, pin, out);
    CHECK_THAT(out[0], WithinAbs(0.5f, 0.04f));
    CHECK_THAT(out[1], WithinAbs(0.f, 0.04f));
    CHECK_THAT(out[2], WithinAbs(0.f, 0.04f));
    CHECK(std::fabs(surf::level_set(b, out)) < 0.05f);
}

TEST_CASE("stl: fine SDF on axis-aligned cube with diagonal shared edges has no interior sign flip",
          "[surf][stl]") {
    // At dx=0.05 the unit cube [-0.5, 0.5]^3 has 23 nodes per axis; nodes on
    // the diagonal plane y == z lie directly in front of the +x face's shared
    // diagonal edge (b,a,a)-(b,b,b).  Without the irrational ray-origin
    // micro-shift and bounded slope, those rays hit the shared edge or walk
    // out of the 3x3 slab and flip interior nodes to positive.
    const auto m = surf::build_sdf(cube_tris(), 0.05f);
    for (int k = -8; k <= 8; ++k)
        for (int j = -8; j <= 8; ++j)
            for (int i = -8; i <= 8; ++i) {
                const float p[3] = {i * 0.05f, j * 0.05f, k * 0.05f};
                REQUIRE(m.level(p) < 0.f);
            }
}

TEST_CASE("stl: ray_entry returns exact triangle normal even near sharp cube edge",
          "[surf][stl]") {
    // Coarse SDF (dx=0.25) smears the normal near the (+x,+y) edge at
    // (0.5, 0.48, 0.0) to roughly (0.7, 0.7, 0).  ray_entry must return the
    // exact hit triangle normal (+1, 0, 0), not the smeared SDF gradient.
    const auto m = surf::build_sdf(cube_tris(), 0.25f);
    const float c[3] = {0.f, 0.f, 0.f};
    const auto b = stl_body(m, c);

    const float o[3] = {1.0f, 0.48f, 0.0f};
    const float d[3] = {-1.0f, 0.0f, 0.0f};
    float hit_nrm[3] = {0.f, 0.f, 0.f};
    const float t = surf::ray_entry(b, o, d, 1e-6f, hit_nrm);
    REQUIRE_THAT(t, WithinAbs(0.5f, 1e-5f));
    CHECK_THAT(hit_nrm[0], WithinAbs(1.f, 1e-5f));
    CHECK_THAT(hit_nrm[1], WithinAbs(0.f, 1e-5f));
    CHECK_THAT(hit_nrm[2], WithinAbs(0.f, 1e-5f));
}

TEST_CASE("stl: millimetre-scale mesh with micrometre step does not underflow tri_hit det",
          "[surf][stl]") {
    // Regression for |det| = |d . (e1 x e2)| ~ L_step * L_tri^2 << 1e-12 m^3:
    // a 0.2 mm cube with a 10 um step has det ~ 1e-5 * (2e-4)^2 = 4e-13 m^3,
    // which the old fixed |det| < 1e-12 guard rejected as parallel.
    std::vector<float> tris = cube_tris();
    for (float& v : tris) v *= 2e-4f;               // [-1e-4, 1e-4]^3 m
    const auto m = surf::build_sdf(tris, 2e-5f);
    const float c[3] = {0.f, 0.f, 0.f};
    const auto b = stl_body(m, c);

    const float o[3] = {-1.05e-4f, 0.f, 0.f};
    const float d[3] = { 1.00e-5f, 0.f, 0.f};       // crosses x = -1e-4 at t = 0.5
    float hit_nrm[3] = {0.f, 0.f, 0.f};
    const float t = surf::ray_entry(b, o, d, 1e-6f, hit_nrm);
    REQUIRE_THAT(t, WithinAbs(0.5f, 1e-4f));
    CHECK_THAT(hit_nrm[0], WithinAbs(-1.f, 1e-5f));
}


