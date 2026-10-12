// surf/analytic_body.hpp — analytic immersed surfaces (level-set collision).
//
// All supported shapes share ONE representation — the centred quadric
//     phi(x) = sum_i ( R^T (x-c) )_i^2 / a_i^2  - 1
// which covers
//   sphere    : a = (r,r,r)
//   ellipsoid : a = (a,b,c) + optional quaternion
//   circle    : a = (r,r,inf) — extruded along z (2-D geometry in a 3-D run)
//   ellipse   : a = (a,b,inf) + rotation about z (`angle`)
// (port of sparta_V2.0 fix_rigid/rigid_ellipsoid analytic-body machinery,
//  static bodies only — no motion, no force tally yet)
//
// A particle's timestep is a segment walk: find the earliest surface hit in
// (root_tol, 1], move to the contact point, apply the wall model, continue
// with the remaining dt.  `exclude` skips the body just bounced off, and
// root_tol rejects t~0 self-rehits — together they prevent micro-bounce
// loops.  Particles starting a step inside a body are pushed to the
// surface (reflecting v only when it points inward).
#pragma once

#include <array>
#include <cstdint>
#include <cmath>
#include "core/types.hpp"

namespace dsmc {

/// Shape tag — kept for config validation & diagnostics; the maths only
/// uses the unified quadric form (extruded axis has inv_axes2 = 0).
enum class SurfShape : std::uint8_t { Sphere, Ellipsoid, Circle, Ellipse };

/// One static analytic wall.  Passed to kernels inside SurfTable (by value).
struct AnalyticBody {
    float center[3];      ///< world-space centre c
    float inv_axes2[3];   ///< 1/a_i^2 per principal axis (0 = extruded)
    float quat[4];        ///< unit quaternion (w,x,y,z), identity = {1,0,0,0}
    float T;              ///< surface temperature [K]
    float alpha;          ///< diffuse accommodation in [0,1]
    float vel[3];         ///< wall velocity (static bodies -> {0,0,0})
    float max_axis;       ///< max(a_i) — bounding radius, AABB reject
    std::uint8_t shape;   ///< SurfShape
    std::uint8_t pad[3];
};

/// Fixed-capacity body list; small enough to pass BY VALUE to kernels.
inline constexpr unsigned kMaxBodies = 8;
template <unsigned MaxB>
struct SurfTable_ {
    std::array<AnalyticBody, MaxB> body{};
    std::uint8_t n = 0;
};
using SurfTable = SurfTable_<kMaxBodies>;

namespace surf {

/// 3x3 rotation matrix for a scalar-first quaternion (row-major r[9]).
DSMC_HD inline void quat_rot(const float q[4], float r[9]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    r[0] = 1.f-2.f*(y*y+z*z); r[1] = 2.f*(x*y-w*z); r[2] = 2.f*(x*z+w*y);
    r[3] = 2.f*(x*y+w*z);   r[4] = 1.f-2.f*(x*x+z*z); r[5] = 2.f*(y*z-w*x);
    r[6] = 2.f*(x*z-w*y);   r[7] = 2.f*(y*z+w*x);   r[8] = 1.f-2.f*(x*x+y*y);
}

/// world -> local: l = R^T (x - c)
DSMC_HD inline void to_local(const AnalyticBody& b, const float x[3],
                             float l[3]) {
    float r[9]; quat_rot(b.quat, r);
    const float m[3] = {x[0]-b.center[0], x[1]-b.center[1],
                        x[2]-b.center[2]};
    for (int i = 0; i < 3; ++i)
        l[i] = r[0*3+i]*m[0] + r[1*3+i]*m[1] + r[2*3+i]*m[2];
}

/// local -> world: w = c + R l
DSMC_HD inline void from_local(const AnalyticBody& b, const float l[3],
                               float w[3]) {
    float r[9]; quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i)
        w[i] = b.center[i] + r[i*3+0]*l[0] + r[i*3+1]*l[1] + r[i*3+2]*l[2];
}

/// Signed level set: negative inside, zero on the surface.
DSMC_HD inline float level_set(const AnalyticBody& b, const float x[3]) {
    float l[3]; to_local(b, x, l);
    return l[0]*l[0]*b.inv_axes2[0] + l[1]*l[1]*b.inv_axes2[1] +
           l[2]*l[2]*b.inv_axes2[2] - 1.f;
}

/// Outward unit normal at world point `x` (x need not lie exactly on the
/// surface — grad phi direction is used).
DSMC_HD inline void normal(const AnalyticBody& b, const float x[3],
                           float n[3]) {
    float l[3]; to_local(b, x, l);
    float gl[3] = {l[0]*b.inv_axes2[0], l[1]*b.inv_axes2[1],
                   l[2]*b.inv_axes2[2]};
    const float len2 = gl[0]*gl[0] + gl[1]*gl[1] + gl[2]*gl[2];
    if (len2 <= 0.f) gl[0] = 1.f;          // degenerate centre
    const float inv = 1.f / sqrtf(gl[0]*gl[0] + gl[1]*gl[1] + gl[2]*gl[2]);
    gl[0] *= inv; gl[1] *= inv; gl[2] *= inv;
    float r[9]; quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i)
        n[i] = r[i*3+0]*gl[0] + r[i*3+1]*gl[1] + r[i*3+2]*gl[2];
}

/// Radial projection of world point `x` onto the surface (direction from
/// the centre through x).  Extruded axes keep their coordinate.
DSMC_HD inline void project_to_surface(const AnalyticBody& b,
                                       const float x[3], float out[3]) {
    float l[3]; to_local(b, x, l);
    // scaled coordinates s_i = l_i * sqrt(inv_axes2_i); norm over active axes
    float n2 = 0.f;
    float s[3];
    for (int i = 0; i < 3; ++i) {
        s[i] = l[i] * sqrtf(b.inv_axes2[i]);
        n2 += s[i] * s[i];
    }
    if (n2 <= 0.f) {                        // at centre: pick +x of frame
        for (int i = 0; i < 3; ++i) l[i] = 0.f;
        l[0] = b.inv_axes2[0] > 0.f ? 1.f / sqrtf(b.inv_axes2[0]) : 0.f;
    } else {
        const float sc = 1.f / sqrtf(n2);
        for (int i = 0; i < 3; ++i)
            if (b.inv_axes2[i] > 0.f) l[i] *= sc;   // active axes -> |s| = 1
    }
    from_local(b, l, out);
}

/// Earliest entry parameter t in (root_tol, 1] of the segment
/// p(t) = x0 + t*d against the quadric, or NO_HIT (> 1).  Caller handles
/// the t=0 / inside-start case first.
inline constexpr float kNoHit = 2.0f;
DSMC_HD inline float ray_entry(const AnalyticBody& b, const float x0[3],
                               const float d[3], float root_tol) {
    // transform to scaled unit space: u_i = local_i * sqrt(inv_axes2_i)
    float l[3], dl[3], r[9];
    to_local(b, x0, l);
    quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i)
        dl[i] = r[0*3+i]*d[0] + r[1*3+i]*d[1] + r[2*3+i]*d[2];
    float u[3], du[3];
    for (int i = 0; i < 3; ++i) {
        const float s = sqrtf(b.inv_axes2[i]);
        u[i]  = l[i]  * s;
        du[i] = dl[i] * s;
    }
    // |u + t*du|^2 = 1  ->  A t^2 + B t + C = 0
    const float A = du[0]*du[0] + du[1]*du[1] + du[2]*du[2];
    if (A <= 0.f) return kNoHit;
    const float B = 2.f * (u[0]*du[0] + u[1]*du[1] + u[2]*du[2]);
    const float C = u[0]*u[0] + u[1]*u[1] + u[2]*u[2] - 1.f;
    const float disc = B*B - 4.f*A*C;
    if (disc <= 0.f) return kNoHit;            // miss or exact tangent
    const float sq = sqrtf(disc);
    const float t = (-B - sq) / (2.f * A);     // entry = smaller root
    return (t > root_tol && t <= 1.f) ? t : kNoHit;
}

} // namespace surf
} // namespace dsmc
