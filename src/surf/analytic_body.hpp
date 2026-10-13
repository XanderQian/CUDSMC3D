// surf/analytic_body.hpp — analytic immersed surfaces (level-set collision).
//
// All supported shapes share ONE representation — the centred quadric
//     phi(x) = sum_i ( R^T (x-c) )_i^2 / a_i^2  - 1
// which covers
//   sphere    : a = (r,r,r)
//   ellipsoid : a = (a,b,c) + optional quaternion
//   circle    : a = (r,r,inf) — extruded along z (2-D geometry in a 3-D run)
//   ellipse   : a = (a,b,inf) + rotation about z (`angle`)
// (port of sparta_V2.0 fix_rigid/rigid_ellipsoid analytic-body machinery —
//  prescribed rigid motion: vel/omega are constant per step, no force tally)
//
// A particle's timestep is a segment walk: find the earliest surface hit in
// (root_tol, 1], move to the contact point, apply the wall model, continue
// with the remaining dt.  `exclude` skips the body just bounced off, and
// root_tol rejects t~0 self-rehits — together they prevent micro-bounce
// loops.  Particles starting a step inside a body are pushed to the
// surface (reflecting v only when it points inward).
//
// Moving bodies: `center`/`quat` are the step-START anchor; a body is
// evaluated at surf::at(b, tau) with tau in [0, dt].  Translation is exact
// (the entry problem stays quadratic in the relative frame); rotation is
// advanced by a constant world-frame omega but the level set of a rotating
// non-axisymmetric body is only correct when the step is short — for
// spheres/circles rotation is irrelevant to the level set and omega only
// enters through the wall velocity v_wall = vel + omega x lever.
#pragma once

#include <array>
#include <cstdint>
#include <cmath>
#include "core/types.hpp"

namespace dsmc {

/// Shape tag — kept for config validation & diagnostics; the maths only
/// uses the unified quadric form (extruded axis has inv_axes2 = 0).
enum class SurfShape : std::uint8_t { Sphere, Ellipsoid, Circle, Ellipse };

/// One analytic wall, possibly in rigid motion.  Passed to kernels inside
/// SurfTable (by value).  `center`/`quat` anchor the body at the step
/// start; `vel` is the centre-of-mass velocity and `omega` the world-frame
/// angular velocity.  `mass > 0` makes the body FREE: vel/omega are state
/// variables updated by the gas impulse tally each step (two-way
/// coupling); `mass <= 0` keeps the prescribed motion constant.
struct AnalyticBody {
    float center[3];      ///< world-space centre c at the step start (xcm)
    float inv_axes2[3];   ///< 1/a_i^2 per principal axis (0 = extruded)
    float quat[4];        ///< unit quaternion (w,x,y,z), identity = {1,0,0,0}
    float T;              ///< surface temperature [K]
    float alpha;          ///< diffuse accommodation in [0,1]
    float vel[3];         ///< centre-of-mass velocity vcm [m/s]
    float omega[3];       ///< world-frame angular velocity [rad/s]
    float mass;           ///< [kg] >0 -> free rigid body
    float inertia[3];     ///< principal moments I_x,I_y,I_z [kg m^2]
    float free_t[3];      ///< translation DOF mask (0/1 per axis)
    float free_r[3];      ///< rotation DOF mask
    float rest;           ///< restitution e for contacts [0,1]
    float mu;             ///< tangential contact damping beta in [0,1]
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

// ------------------------------------------------------ rigid kinematics --

/// Advance the orientation by a constant world-frame angular velocity over
/// `dt` seconds: quat <- q_omega x quat with q_omega = exp(omega*dt/2).
/// Exact for constant omega; for spheres/circles the level set is
/// rotation-invariant so this only affects the (unused) frame.
DSMC_HD inline void advance_quat(AnalyticBody& b, float dt) {
    const float w2 = b.omega[0]*b.omega[0] + b.omega[1]*b.omega[1] +
                     b.omega[2]*b.omega[2];
    if (w2 <= 0.f) return;
    const float wmag = sqrtf(w2);
    const float ha = 0.5f * wmag * dt;
    const float s  = sinf(ha) / wmag;
    const float qw[4] = {cosf(ha), s*b.omega[0], s*b.omega[1], s*b.omega[2]};
    const float q[4]  = {b.quat[0], b.quat[1], b.quat[2], b.quat[3]};
    // Hamilton product q_omega x q
    b.quat[0] = qw[0]*q[0] - qw[1]*q[1] - qw[2]*q[2] - qw[3]*q[3];
    b.quat[1] = qw[0]*q[1] + qw[1]*q[0] + qw[2]*q[3] - qw[3]*q[2];
    b.quat[2] = qw[0]*q[2] - qw[1]*q[3] + qw[2]*q[0] + qw[3]*q[1];
    b.quat[3] = qw[0]*q[3] + qw[1]*q[2] - qw[2]*q[1] + qw[3]*q[0];
    const float n = 1.f / sqrtf(b.quat[0]*b.quat[0] + b.quat[1]*b.quat[1] +
                                b.quat[2]*b.quat[2] + b.quat[3]*b.quat[3]);
    for (int i = 0; i < 4; ++i) b.quat[i] *= n;
}

/// The body state at step-local time `tau` [s] since the step-start anchor:
/// centre advected by vel, orientation rotated by omega.  Translation is
/// exact; for a rotating non-axisymmetric body the orientation at tau is
/// correct but the segment-entry problem is still solved against the
/// state at the segment start (per-segment frozen orientation — the
/// rigorous swept-quadric solve is a later-phase feature).
DSMC_HD inline AnalyticBody at(const AnalyticBody& b, float tau) {
    AnalyticBody r = b;
    for (int i = 0; i < 3; ++i) r.center[i] += b.vel[i] * tau;
    advance_quat(r, tau);
    return r;
}

/// Wall velocity at a contact point: v_wall = vcm + omega x lever,
/// where lever is the contact point relative to the centre.
DSMC_HD inline void wall_velocity(const AnalyticBody& b, const float lever[3],
                                  float vw[3]) {
    vw[0] = b.vel[0] + b.omega[1]*lever[2] - b.omega[2]*lever[1];
    vw[1] = b.vel[1] + b.omega[2]*lever[0] - b.omega[0]*lever[2];
    vw[2] = b.vel[2] + b.omega[0]*lever[1] - b.omega[1]*lever[0];
}

/// True when the body moves within a step (used to decide whether the
/// per-iteration engulf fix-up and the moving-frame entry are needed).
DSMC_HD inline bool moves(const AnalyticBody& b) {
    return b.vel[0] != 0.f || b.vel[1] != 0.f || b.vel[2] != 0.f ||
           b.omega[0] != 0.f || b.omega[1] != 0.f || b.omega[2] != 0.f;
}

// ------------------------------------------------------ free dynamics -----

/// Apply a linear impulse `imp` [N s] and angular impulse `ang` [N m s] to
/// a free body (mass > 0):  vcm += imp/m,  omega += I^-1_world * ang.
/// The inertia tensor is interpreted in the body's principal axes and
/// rotated to the world frame by the current quaternion; `free_t`/`free_r`
/// gate each channel (locked DOF keeps its current value).  Gyroscopic
/// precession between steps is neglected — fine at DSMC time steps.
DSMC_HD inline void kick_body(AnalyticBody& b, const double imp[3],
                              const double ang[3]) {
    if (b.mass <= 0.f) return;
    for (int d = 0; d < 3; ++d)
        b.vel[d] += static_cast<float>(b.free_t[d] * imp[d] / b.mass);
    // world-frame inertia inverse: I^-1 = R diag(1/I_k) R^T
    float r[9]; quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i) {
        float acc = 0.f;
        for (int k = 0; k < 3; ++k) {
            if (b.inertia[k] <= 0.f) continue;
            const float s = r[i*3+k] / b.inertia[k];
            acc += s * (r[0*3+k]*ang[0] + r[1*3+k]*ang[1] +
                        r[2*3+k]*ang[2]);
        }
        b.omega[i] += b.free_r[i] * acc;
    }
}

/// Impulse J applied at a surface point: linear kick plus the angular
/// kick free_r ∘ I^-1_world (lever x J).  mass <= 0 -> no-op.
DSMC_HD inline void apply_impulse(AnalyticBody& b, const float J[3],
                                  const float lever[3]) {
    if (b.mass <= 0.f) return;
    for (int d = 0; d < 3; ++d)
        b.vel[d] += b.free_t[d] * J[d] / b.mass;
    const float L[3] = {lever[1]*J[2] - lever[2]*J[1],
                        lever[2]*J[0] - lever[0]*J[2],
                        lever[0]*J[1] - lever[1]*J[0]};
    float r[9]; quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i) {
        float acc = 0.f;
        for (int k = 0; k < 3; ++k) {
            if (b.inertia[k] <= 0.f) continue;
            acc += r[i*3+k] / b.inertia[k] *
                   (r[0*3+k]*L[0] + r[1*3+k]*L[1] + r[2*3+k]*L[2]);
        }
        b.omega[i] += b.free_r[i] * acc;
    }
}

// ---------------------------------------------------------- contacts -----

/// Round shapes eligible for analytic contact (ellipse/ellipsoid need an
/// iterative closest-point solve — deferred).
DSMC_HD inline bool round(const AnalyticBody& b) {
    const auto s = static_cast<SurfShape>(b.shape);
    return s == SurfShape::Sphere || s == SurfShape::Circle;
}

/// Effective inverse mass of `b` along unit direction `u` — the DOF mask
/// makes locked axes immovable, mass <= 0 acts as an infinite mass.
DSMC_HD inline float inv_mass_dir(const AnalyticBody& b, const float u[3]) {
    if (b.mass <= 0.f) return 0.f;
    const float w = u[0]*u[0]*b.free_t[0] + u[1]*u[1]*b.free_t[1] +
                    u[2]*u[2]*b.free_t[2];
    return w / b.mass;
}

/// Rotational part of the tangential effective inverse mass: a tangential
/// contact impulse spins a round body about lever x t, gaining surface
/// speed j_t*r^2/I.  Isotropic-inertia approximation (exact for
/// sphere/circle) gated by the mean rotation mask.
DSMC_HD inline float inv_mass_rot(const AnalyticBody& b) {
    if (b.mass <= 0.f || b.inertia[0] <= 0.f) return 0.f;
    const float fr = (b.free_r[0] + b.free_r[1] + b.free_r[2]) / 3.f;
    return fr * b.max_axis * b.max_axis / b.inertia[0];
}

/// Contact test between two round bodies.  Circles are z-extruded
/// cylinders so any pair involving a circle is measured in the xy plane.
/// On hit: n = unit normal A->B, depth = penetration > 0, xc = mean
/// contact point.
DSMC_HD inline bool contact_pair(const AnalyticBody& A,
                                 const AnalyticBody& B,
                                 float n[3], float& depth, float xc[3]) {
    const bool planar = static_cast<SurfShape>(A.shape) == SurfShape::Circle ||
                        static_cast<SurfShape>(B.shape) == SurfShape::Circle;
    float d[3] = {B.center[0] - A.center[0], B.center[1] - A.center[1],
                  B.center[2] - A.center[2]};
    if (planar) d[2] = 0.f;
    const float dist = sqrtf(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
    const float rr = A.max_axis + B.max_axis;
    if (dist >= rr) return false;
    if (dist > 1e-30f) {
        const float inv = 1.f / dist;
        n[0] = d[0]*inv; n[1] = d[1]*inv; n[2] = d[2]*inv;
    } else { n[0] = 1.f; n[1] = n[2] = 0.f; }
    depth = rr - dist;
    const float sA = A.max_axis - 0.5f * depth;
    xc[0] = A.center[0] + n[0]*sA;
    xc[1] = A.center[1] + n[1]*sA;
    xc[2] = A.center[2] + n[2]*sA;
    return true;
}

/// Resolve a round-body contact: restitution impulse along n (e in [0,1]),
/// tangential damping impulse (beta in [0,1]) that bleeds off relative
/// slip and spins the bodies, then positional de-penetration split by the
/// inverse-mass weights along n.  Immovable bodies act as constraints.
DSMC_HD inline void resolve_pair(AnalyticBody& A, AnalyticBody& B,
                                 const float n[3], float depth,
                                 const float xc[3]) {
    const float lA[3] = {xc[0]-A.center[0], xc[1]-A.center[1],
                         xc[2]-A.center[2]};
    const float lB[3] = {xc[0]-B.center[0], xc[1]-B.center[1],
                         xc[2]-B.center[2]};
    float vrel[3];
    for (int d = 0; d < 3; ++d) {
        const float vA = A.vel[d] +
            A.omega[(d+1)%3]*lA[(d+2)%3] - A.omega[(d+2)%3]*lA[(d+1)%3];
        const float vB = B.vel[d] +
            B.omega[(d+1)%3]*lB[(d+2)%3] - B.omega[(d+2)%3]*lB[(d+1)%3];
        vrel[d] = vB - vA;
    }
    const float vn = vrel[0]*n[0] + vrel[1]*n[1] + vrel[2]*n[2];
    const float e = sqrtf(fmaxf(A.rest * B.rest, 0.f));
    const float wA = inv_mass_dir(A, n), wB = inv_mass_dir(B, n);
    if (vn < 0.f && wA + wB > 0.f) {           // approaching -> impulse
        const float jn = -(1.f + e) * vn / (wA + wB);
        const float JA[3] = {-jn*n[0], -jn*n[1], -jn*n[2]};
        const float JB[3] = { jn*n[0],  jn*n[1],  jn*n[2]};
        apply_impulse(A, JA, lA);
        apply_impulse(B, JB, lB);
    }
    const float beta = fminf(A.mu, B.mu);      // tangential slip damping
    float vt[3];
    for (int d = 0; d < 3; ++d) vt[d] = vrel[d] - vn*n[d];
    const float vtm = sqrtf(vt[0]*vt[0] + vt[1]*vt[1] + vt[2]*vt[2]);
    if (vtm > 1e-30f && beta > 0.f) {
        const float t[3] = {vt[0]/vtm, vt[1]/vtm, vt[2]/vtm};
        const float wt = inv_mass_dir(A, t) + inv_mass_rot(A) +
                         inv_mass_dir(B, t) + inv_mass_rot(B);
        if (wt > 0.f) {
            const float jt = -beta * vtm / wt;   // bleed slip toward 0
            const float JA[3] = {-jt*t[0], -jt*t[1], -jt*t[2]};
            const float JB[3] = { jt*t[0],  jt*t[1],  jt*t[2]};
            apply_impulse(A, JA, lA);
            apply_impulse(B, JB, lB);
        }
    }
    if (wA + wB > 0.f) {                        // de-penetrate along n
        const float corr = depth / (wA + wB);
        for (int d = 0; d < 3; ++d) {
            A.center[d] -= n[d] * corr * wA * A.free_t[d];
            B.center[d] += n[d] * corr * wB * B.free_t[d];
        }
    }
}

/// Contact between a round body and an axis-aligned domain wall face
/// (face = 2*axis + side, side 0 = lo / 1 = hi).  n points INTO the
/// domain; depth = penetration.  Skips z walls for z-extruded circles
/// (infinite cylinders have no cap) — and any non-round body.
DSMC_HD inline bool contact_wall(const AnalyticBody& b, int face,
                                 float lo, float hi,
                                 float n[3], float& depth, float xc[3]) {
    if (!round(b)) return false;
    const int ax = face / 2, side = face & 1;
    if (static_cast<SurfShape>(b.shape) == SurfShape::Circle && ax == 2)
        return false;                       // extruded: no z end-cap
    const float dist = side == 0 ? b.center[ax] - lo : hi - b.center[ax];
    if (dist >= b.max_axis) return false;
    n[0] = n[1] = n[2] = 0.f;
    n[ax] = side == 0 ? 1.f : -1.f;
    depth = b.max_axis - dist;
    for (int d = 0; d < 3; ++d) xc[d] = b.center[d] - n[d] * b.max_axis;
    return true;
}

/// Resolve a body-wall contact with the body's own restitution/friction;
/// the wall is immovable.  Position is clamped to a grazing distance.
DSMC_HD inline void resolve_wall(AnalyticBody& b, int ax, int side,
                                 float lo, float hi,
                                 const float n[3], float depth,
                                 const float xc[3]) {
    const float lever[3] = {xc[0]-b.center[0], xc[1]-b.center[1],
                            xc[2]-b.center[2]};
    float vc[3];
    for (int d = 0; d < 3; ++d)
        vc[d] = b.vel[d] +
            b.omega[(d+1)%3]*lever[(d+2)%3] -
            b.omega[(d+2)%3]*lever[(d+1)%3];
    const float vn = vc[0]*n[0] + vc[1]*n[1] + vc[2]*n[2];
    const float w = inv_mass_dir(b, n);
    if (vn < 0.f && w > 0.f) {
        const float jn = -(1.f + b.rest) * vn / w;
        const float J[3] = {jn*n[0], jn*n[1], jn*n[2]};
        apply_impulse(b, J, lever);
    }
    float vt[3];
    for (int d = 0; d < 3; ++d) vt[d] = vc[d] - vn*n[d];
    const float vtm = sqrtf(vt[0]*vt[0] + vt[1]*vt[1] + vt[2]*vt[2]);
    if (vtm > 1e-30f && b.mu > 0.f) {
        const float t[3] = {vt[0]/vtm, vt[1]/vtm, vt[2]/vtm};
        const float wt = inv_mass_dir(b, t) + inv_mass_rot(b);
        if (wt > 0.f) {
            const float jt = -b.mu * vtm / wt;
            const float J[3] = {jt*t[0], jt*t[1], jt*t[2]};
            apply_impulse(b, J, lever);
        }
    }
    // clamp the centre to grazing distance along the wall normal
    b.center[ax] = side == 0 ? lo + b.max_axis : hi - b.max_axis;
}

} // namespace surf
} // namespace dsmc
