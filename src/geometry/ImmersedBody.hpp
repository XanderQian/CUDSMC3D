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
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

/// Shape tag — kept for config validation & diagnostics; the maths only
/// uses the unified quadric form (extruded axis has inv_axes2 = 0), plus
/// Stl for triangle-mesh bodies sampled through a body-local SDF.
enum class SurfaceShape : std::uint8_t { Sphere, Ellipsoid, Circle, Ellipse,
                                      Stl };

/// One analytic wall, possibly in rigid motion.  Passed to kernels inside
/// SurfTable (by value).  `center`/`quat` anchor the body at the step
/// start; `vel` is the centre-of-mass velocity and `omega` the world-frame
/// angular velocity.  `mass > 0` makes the body FREE: vel/omega are state
/// variables updated by the gas impulse tally each step (two-way
/// coupling); `mass <= 0` keeps the prescribed motion constant.
struct ImmersedBody {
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
    std::uint8_t mesh;    ///< index into Config::stl (shape == Stl)
    std::uint8_t pad[2];
    // ---- STL body fields (shape == SurfShape::Stl) -----------------------
    // All pointers are DEVICE pointers, patched by the solver at init.
    // The SDF is a node-centred grid on the body-local AABB; voxels =
    // (sdf_n-1)^3 cells, each carrying a CSR list of overlapping tris.
    const float* sdf;       ///< [n0*n1*n2] signed distance [m], <0 inside
    const int*   vox_off;   ///< [nvox+1] CSR offsets into vox_tris
    const int*   vox_tris;  ///< triangle indices per voxel
    const float* tris;      ///< [9*ntris] local-frame vertex coords
    int   ntris;
    int   sdf_n[3];         ///< node counts per axis
    float sdf_lo[3];        ///< local coords of node (0,0,0)
    float sdf_dx;           ///< node spacing [m]
    float pad3;
    // ---- internal conduction (body-fitted tet mesh, optional) --------
    // Active when cond >= 0.  All pointers are DEVICE pointers patched
    // by the solver; data lives in the body-local material frame so a
    // moving/rotating body carries its temperature field for free.
    const float* cond_nodes;    ///< [3*cond_nnode] body-local node coords
    const int*   cond_bfaces;   ///< [3*cond_nface] boundary face node ids
    const int*   cond_fvox_off; ///< [nvox+1] CSR -> cond_fvox_list
    const int*   cond_fvox_list;///< boundary-face indices per voxel
    const float* cond_T;        ///< [nnode] nodal temperature field [K]
    double*      cond_q;        ///< [nnode] energy deposition tally [J]
    int   cond_nnode;
    int   cond_nface;
    int   cond_fvox_n[3];       ///< face-bucket grid dims
    float cond_fvox_lo[3];      ///< grid origin (body-local)
    float cond_fvox_dx;         ///< grid spacing [m]
    std::int8_t cond;           ///< index into Config::cond (-1 = off)
    std::uint8_t cond_dim;      ///< mesh dimension: 3 (tets) or 2 (tris)
    std::uint8_t pad4[2];
};

/// Fixed-capacity body list (host layout).  Device kernels do NOT take it
/// by value — the whole table is staged in __constant__ g_surf by
/// upload_surf_table() before each launch (64 bodies ~ 12 KB fits easily).
inline constexpr unsigned kMaxBodies = 64;
template <unsigned MaxB>
struct ImmersedBodyTable {
    std::array<ImmersedBody, MaxB> body{};
    std::uint8_t n = 0;
};
using SurfTable = ImmersedBodyTable<kMaxBodies>;

namespace surf {

/// 3x3 rotation matrix for a scalar-first quaternion (row-major r[9]).
DSMC_HD inline void quat_rot(const float q[4], float r[9]) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    r[0] = 1.f-2.f*(y*y+z*z); r[1] = 2.f*(x*y-w*z); r[2] = 2.f*(x*z+w*y);
    r[3] = 2.f*(x*y+w*z);   r[4] = 1.f-2.f*(x*x+z*z); r[5] = 2.f*(y*z-w*x);
    r[6] = 2.f*(x*z-w*y);   r[7] = 2.f*(y*z+w*x);   r[8] = 1.f-2.f*(x*x+y*y);
}

/// world -> local: l = R^T (x - c)
DSMC_HD inline void to_local(const ImmersedBody& b, const float x[3],
                             float l[3]) {
    float r[9]; quat_rot(b.quat, r);
    const float m[3] = {x[0]-b.center[0], x[1]-b.center[1],
                        x[2]-b.center[2]};
    for (int i = 0; i < 3; ++i)
        l[i] = r[0*3+i]*m[0] + r[1*3+i]*m[1] + r[2*3+i]*m[2];
}

/// local -> world: w = c + R l
DSMC_HD inline void from_local(const ImmersedBody& b, const float l[3],
                               float w[3]) {
    float r[9]; quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i)
        w[i] = b.center[i] + r[i*3+0]*l[0] + r[i*3+1]*l[1] + r[i*3+2]*l[2];
}

/// Signed level set: negative inside, zero on the surface.
DSMC_HD inline float level_set(const ImmersedBody& b, const float x[3]);

// ------------------------------------------------------ STL / SDF ------

/// Trilinear SDF sample at body-local point `l`.  Points outside the SDF
/// AABB evaluate the field at the box-clamped point plus the gap distance
/// — the field keeps increasing outward so gradients stay outward too.
DSMC_HD inline float sdf_at(const ImmersedBody& b, const float l[3]) {
    const float hi[3] = {
        b.sdf_lo[0] + (b.sdf_n[0] - 1) * b.sdf_dx,
        b.sdf_lo[1] + (b.sdf_n[1] - 1) * b.sdf_dx,
        b.sdf_lo[2] + (b.sdf_n[2] - 1) * b.sdf_dx};
    float cl[3];
    float db2 = 0.f;                     // squared distance to the box
    for (int d = 0; d < 3; ++d) {
        cl[d] = l[d];
        if (l[d] < b.sdf_lo[d]) { db2 += (b.sdf_lo[d] - l[d]) *
                                       (b.sdf_lo[d] - l[d]);
                                  cl[d] = b.sdf_lo[d]; }
        else if (l[d] > hi[d])  { db2 += (l[d] - hi[d]) * (l[d] - hi[d]);
                                  cl[d] = hi[d]; }
    }
    float g[3]; int iv[3];
    for (int d = 0; d < 3; ++d) {
        g[d] = (cl[d] - b.sdf_lo[d]) / b.sdf_dx;
        iv[d] = static_cast<int>(g[d]);
        if (iv[d] < 0) iv[d] = 0;
        if (iv[d] > b.sdf_n[d] - 2) iv[d] = b.sdf_n[d] - 2;
        g[d] -= static_cast<float>(iv[d]);       // fractional part in [0,1]
    }
    const int nx = b.sdf_n[0], nxy = b.sdf_n[0] * b.sdf_n[1];
    const int base = iv[0] + nx * (iv[1] + b.sdf_n[1] * iv[2]);
    float c[2][2][2];
    for (int k = 0; k < 2; ++k)
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i)
                c[k][j][i] = b.sdf[base + i + nx * j + nxy * k];
    const float fx = g[0], fy = g[1], fz = g[2];
    float acc = 0.f;
    for (int k = 0; k < 2; ++k) {
        const float wz = k ? fz : 1.f - fz;
        for (int j = 0; j < 2; ++j) {
            const float wy = j ? fy : 1.f - fy;
            for (int i = 0; i < 2; ++i) {
                const float wx = i ? fx : 1.f - fx;
                acc += c[k][j][i] * wx * wy * wz;
            }
        }
    }
    return acc + sqrtf(db2);             // + gap distance when off-box
}

/// SDF gradient at body-local point `l` via central differences.
DSMC_HD inline void sdf_grad_local(const ImmersedBody& b, const float l[3],
                                   float g[3]) {
    const float h = 0.25f * b.sdf_dx;
    for (int d = 0; d < 3; ++d) {
        float lp[3] = {l[0], l[1], l[2]};
        float lm[3] = {l[0], l[1], l[2]};
        lp[d] += h; lm[d] -= h;
        g[d] = (sdf_at(b, lp) - sdf_at(b, lm)) / (2.f * h);
    }
}

/// Signed level set: negative inside, zero on the surface.
DSMC_HD inline float level_set(const ImmersedBody& b, const float x[3]) {
    float l[3]; to_local(b, x, l);
    if (static_cast<SurfaceShape>(b.shape) == SurfaceShape::Stl)
        return sdf_at(b, l);
    return l[0]*l[0]*b.inv_axes2[0] + l[1]*l[1]*b.inv_axes2[1] +
           l[2]*l[2]*b.inv_axes2[2] - 1.f;
}

/// Outward unit normal at world point `x` (x need not lie exactly on the
/// surface — grad phi direction is used).
DSMC_HD inline void normal(const ImmersedBody& b, const float x[3],
                           float n[3]) {
    float l[3]; to_local(b, x, l);
    float gl[3];
    if (static_cast<SurfaceShape>(b.shape) == SurfaceShape::Stl) {
        sdf_grad_local(b, l, gl);
        const float gm = sqrtf(gl[0]*gl[0] + gl[1]*gl[1] + gl[2]*gl[2]);
        if (gm > 1e-30f) { gl[0]/=gm; gl[1]/=gm; gl[2]/=gm; }
        else gl[0] = 1.f, gl[1] = gl[2] = 0.f;
    } else {
        gl[0] = l[0]*b.inv_axes2[0]; gl[1] = l[1]*b.inv_axes2[1];
        gl[2] = l[2]*b.inv_axes2[2];
        const float len2 = gl[0]*gl[0] + gl[1]*gl[1] + gl[2]*gl[2];
        if (len2 <= 0.f) gl[0] = 1.f;          // degenerate centre
        const float inv = 1.f / sqrtf(gl[0]*gl[0] + gl[1]*gl[1] +
                                      gl[2]*gl[2]);
        gl[0] *= inv; gl[1] *= inv; gl[2] *= inv;
    }
    float r[9]; quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i)
        n[i] = r[i*3+0]*gl[0] + r[i*3+1]*gl[1] + r[i*3+2]*gl[2];
}

/// Radial projection of world point `x` onto the surface (direction from
/// the centre through x).  Extruded axes keep their coordinate.
DSMC_HD inline void project_to_surface(const ImmersedBody& b,
                                       const float x[3], float out[3]) {
    float l[3]; to_local(b, x, l);
    if (static_cast<SurfaceShape>(b.shape) == SurfaceShape::Stl) {
        // Newton along the SDF gradient: phi is ~distance so the step
        // l -= phi*g/|g|^2 lands on the surface in a few iterations.
        const float hix = b.sdf_lo[0] + (b.sdf_n[0]-1)*b.sdf_dx;
        const float hiy = b.sdf_lo[1] + (b.sdf_n[1]-1)*b.sdf_dx;
        const float hiz = b.sdf_lo[2] + (b.sdf_n[2]-1)*b.sdf_dx;
        for (int it = 0; it < 8; ++it) {
            const float phi = sdf_at(b, l);
            if (fabsf(phi) < 1e-4f * b.sdf_dx) break;
            float g[3]; sdf_grad_local(b, l, g);
            const float g2 = g[0]*g[0] + g[1]*g[1] + g[2]*g[2];
            if (g2 < 1e-12f) break;
            const float s = phi / g2;
            l[0] -= s*g[0]; l[1] -= s*g[1]; l[2] -= s*g[2];
            l[0] = fminf(fmaxf(l[0], b.sdf_lo[0]), hix);
            l[1] = fminf(fmaxf(l[1], b.sdf_lo[1]), hiy);
            l[2] = fminf(fmaxf(l[2], b.sdf_lo[2]), hiz);
        }
        from_local(b, l, out);
        return;
    }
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

/// Möller–Trumbore segment/triangle test in the body-local frame.
/// T = 9 flat vertex coords (v0,v1,v2); the hit must fall in (t_lo,t_hi].
/// Two-sided: DSMC treats both faces as wall.
DSMC_HD inline float tri_hit(const float* T, const float o[3],
                             const float d[3], float t_lo, float t_hi) {
    const float e1[3] = {T[3]-T[0], T[4]-T[1], T[5]-T[2]};
    const float e2[3] = {T[6]-T[0], T[7]-T[1], T[8]-T[2]};
    const float px = d[1]*e2[2] - d[2]*e2[1];
    const float py = d[2]*e2[0] - d[0]*e2[2];
    const float pz = d[0]*e2[1] - d[1]*e2[0];
    const float det = e1[0]*px + e1[1]*py + e1[2]*pz;
    const float scale2 = (e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]) *
                         (px*px + py*py + pz*pz);
    if (det * det <= 1e-16f * scale2) return kNoHit;
    const float inv = 1.f / det;
    const float tv[3] = {o[0]-T[0], o[1]-T[1], o[2]-T[2]};
    const float u = (tv[0]*px + tv[1]*py + tv[2]*pz) * inv;
    if (u < -1e-6f || u > 1.f + 1e-6f) return kNoHit;
    const float qx = tv[1]*e1[2] - tv[2]*e1[1];
    const float qy = tv[2]*e1[0] - tv[0]*e1[2];
    const float qz = tv[0]*e1[1] - tv[1]*e1[0];
    const float v = (d[0]*qx + d[1]*qy + d[2]*qz) * inv;
    if (v < -1e-6f || u + v > 1.f + 1e-6f) return kNoHit;
    const float t = (e2[0]*qx + e2[1]*qy + e2[2]*qz) * inv;
    return (t > t_lo && t <= t_hi) ? t : kNoHit;
}

/// STL body entry: transform the segment to the body-local frame, clip it
/// against the SDF AABB, then voxel-walk (3D DDA) the triangle lists with
/// Möller–Trumbore tests.  Falls back to an SDF bisection when the tri
/// test misses a sign change (thin features / degenerate indexing).
/// When `hit_nrm` is non-null, writes the outward world-frame unit normal
/// of the hit triangle (or the SDF gradient normal on the fallback path).
DSMC_HD inline float ray_entry_stl(const ImmersedBody& b, const float x0[3],
                                   const float d[3], float root_tol,
                                   float* hit_nrm = nullptr) {
    float l[3], dl[3], r[9];
    to_local(b, x0, l);
    quat_rot(b.quat, r);
    for (int i = 0; i < 3; ++i)
        dl[i] = r[0*3+i]*d[0] + r[1*3+i]*d[1] + r[2*3+i]*d[2];
    // clip the segment against the SDF AABB -> [t0, t1]
    float t0 = 0.f, t1 = 1.f;
    float hi[3];
    for (int i = 0; i < 3; ++i) {
        hi[i] = b.sdf_lo[i] + (b.sdf_n[i] - 1) * b.sdf_dx;
        if (dl[i] > -1e-30f && dl[i] < 1e-30f) {
            if (l[i] < b.sdf_lo[i] || l[i] > hi[i]) return kNoHit;
        } else {
            float ta = (b.sdf_lo[i] - l[i]) / dl[i];
            float tb = (hi[i] - l[i]) / dl[i];
            if (ta > tb) { const float s = ta; ta = tb; tb = s; }
            if (ta > t0) t0 = ta;
            if (tb < t1) t1 = tb;
            if (t0 > t1) return kNoHit;
        }
    }
    if (t1 <= root_tol) return kNoHit;
    // 3D-DDA over the (n-1)^3 voxels between SDF nodes
    const int m[3] = {b.sdf_n[0]-1, b.sdf_n[1]-1, b.sdf_n[2]-1};
    const float t = fmaxf(t0, 0.f);
    int iv[3];
    for (int i = 0; i < 3; ++i) {
        const float g = (l[i] + t*dl[i] - b.sdf_lo[i]) / b.sdf_dx;
        iv[i] = static_cast<int>(g);
        if (iv[i] < 0) iv[i] = 0;
        if (iv[i] >= m[i]) iv[i] = m[i] - 1;
    }
    float tn[3], td[3];
    int st[3];
    for (int i = 0; i < 3; ++i) {
        st[i] = dl[i] > 0.f ? 1 : (dl[i] < 0.f ? -1 : 0);
        if (st[i] > 0)
            tn[i] = (b.sdf_lo[i] + (iv[i]+1)*b.sdf_dx - l[i]) / dl[i];
        else if (st[i] < 0)
            tn[i] = (b.sdf_lo[i] + iv[i]*b.sdf_dx - l[i]) / dl[i];
        else tn[i] = 1e30f;
        td[i] = st[i] != 0 ? b.sdf_dx / fabsf(dl[i]) : 1e30f;
    }
    float best = kNoHit;
    int best_tri = -1;
    const int max_iter = m[0] + m[1] + m[2] + 2;
    for (int it = 0; it < max_iter; ++it) {
        const float t_exit = fminf(tn[0], fminf(tn[1], tn[2]));
        const float t_lim  = fminf(t_exit, t1);
        const int v = iv[0] + m[0] * (iv[1] + m[1] * iv[2]);
        for (int q = b.vox_off[v]; q < b.vox_off[v+1]; ++q) {
            const int ti = b.vox_tris[q];
            const float th = tri_hit(b.tris + 9 * ti,
                                     l, dl, root_tol, t_lim);
            if (th < best) { best = th; best_tri = ti; }
        }
        if (best <= t_exit || t_exit >= t1) break;
        int ax = 0;
        if (tn[1] < tn[0]) ax = 1;
        if (tn[2] < tn[ax]) ax = 2;
        iv[ax] += st[ax];
        tn[ax] += td[ax];
        if (iv[ax] < 0 || iv[ax] >= m[ax]) break;
    }
    if (best <= 1.f) {
        if (hit_nrm && best_tri >= 0) {
            const float* T = b.tris + 9 * best_tri;
            const float e1[3] = {T[3]-T[0], T[4]-T[1], T[5]-T[2]};
            const float e2[3] = {T[6]-T[0], T[7]-T[1], T[8]-T[2]};
            float nl[3] = {e1[1]*e2[2] - e1[2]*e2[1],
                           e1[2]*e2[0] - e1[0]*e2[2],
                           e1[0]*e2[1] - e1[1]*e2[0]};
            const float nm = sqrtf(nl[0]*nl[0] + nl[1]*nl[1] + nl[2]*nl[2]);
            if (nm > 1e-30f) {
                const float sgn = (nl[0]*dl[0] + nl[1]*dl[1] + nl[2]*dl[2] > 0.f)
                                  ? -1.f / nm : 1.f / nm;
                nl[0] *= sgn; nl[1] *= sgn; nl[2] *= sgn;
                for (int i = 0; i < 3; ++i)
                    hit_nrm[i] = r[i*3+0]*nl[0] + r[i*3+1]*nl[1] + r[i*3+2]*nl[2];
            } else {
                const float xh[3] = {x0[0]+best*d[0], x0[1]+best*d[1],
                                     x0[2]+best*d[2]};
                normal(b, xh, hit_nrm);
            }
        }
        return best;
    }
    // SDF fallback: locate the first sign change on [t0, t1], bisect.
    float lp[3] = {l[0] + t0*dl[0], l[1] + t0*dl[1], l[2] + t0*dl[2]};
    float pa = sdf_at(b, lp);
    if (pa < 0.f) return kNoHit;              // starts inside -> not entry
    float ta = t0;
    for (int s = 1; s <= 8; ++s) {
        const float tb = t0 + (t1 - t0) * s * 0.125f;
        const float pb[3] = {l[0] + tb*dl[0], l[1] + tb*dl[1],
                             l[2] + tb*dl[2]};
        if (sdf_at(b, pb) >= 0.f) { ta = tb; continue; }
        // bisect on [ta, tb]
        float lo_t = ta, hi_t = tb;
        for (int it = 0; it < 14; ++it) {
            const float tm = 0.5f * (lo_t + hi_t);
            const float pm[3] = {l[0] + tm*dl[0], l[1] + tm*dl[1],
                                 l[2] + tm*dl[2]};
            if (sdf_at(b, pm) >= 0.f) lo_t = tm; else hi_t = tm;
        }
        const float t = hi_t;
        if (t > root_tol && t <= 1.f) {
            if (hit_nrm) {
                const float xh[3] = {x0[0]+t*d[0], x0[1]+t*d[1], x0[2]+t*d[2]};
                normal(b, xh, hit_nrm);
            }
            return t;
        }
        return kNoHit;
    }
    return kNoHit;
}

/// Earliest entry parameter t in (root_tol, 1] of the segment
/// p(t) = x0 + t*d against the quadric, or NO_HIT (> 1).  Caller handles
/// the t=0 / inside-start case first.  When `hit_nrm` is non-null, writes
/// the outward world-frame unit normal at the entry point.
DSMC_HD inline float ray_entry(const ImmersedBody& b, const float x0[3],
                               const float d[3], float root_tol,
                               float* hit_nrm = nullptr) {
    if (static_cast<SurfaceShape>(b.shape) == SurfaceShape::Stl)
        return ray_entry_stl(b, x0, d, root_tol, hit_nrm);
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
    if (t > root_tol && t <= 1.f) {
        if (hit_nrm) {
            const float xh[3] = {x0[0]+t*d[0], x0[1]+t*d[1], x0[2]+t*d[2]};
            normal(b, xh, hit_nrm);
        }
        return t;
    }
    return kNoHit;
}

// ------------------------------------------------------ rigid kinematics --

/// Advance the orientation by a constant world-frame angular velocity over
/// `dt` seconds: quat <- q_omega x quat with q_omega = exp(omega*dt/2).
/// Exact for constant omega; for spheres/circles the level set is
/// rotation-invariant so this only affects the (unused) frame.
DSMC_HD inline void advance_quat(ImmersedBody& b, float dt) {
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
DSMC_HD inline ImmersedBody at(const ImmersedBody& b, float tau) {
    ImmersedBody r = b;
    for (int i = 0; i < 3; ++i) r.center[i] += b.vel[i] * tau;
    advance_quat(r, tau);
    return r;
}

/// Wall velocity at a contact point: v_wall = vcm + omega x lever,
/// where lever is the contact point relative to the centre.
DSMC_HD inline void wall_velocity(const ImmersedBody& b, const float lever[3],
                                  float vw[3]) {
    vw[0] = b.vel[0] + b.omega[1]*lever[2] - b.omega[2]*lever[1];
    vw[1] = b.vel[1] + b.omega[2]*lever[0] - b.omega[0]*lever[2];
    vw[2] = b.vel[2] + b.omega[0]*lever[1] - b.omega[1]*lever[0];
}

/// True when the body moves within a step (used to decide whether the
/// per-iteration engulf fix-up and the moving-frame entry are needed).
DSMC_HD inline bool moves(const ImmersedBody& b) {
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
DSMC_HD inline void kick_body(ImmersedBody& b, const double imp[3],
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
DSMC_HD inline void apply_impulse(ImmersedBody& b, const float J[3],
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
DSMC_HD inline bool round(const ImmersedBody& b) {
    const auto s = static_cast<SurfaceShape>(b.shape);
    return s == SurfaceShape::Sphere || s == SurfaceShape::Circle;
}

/// Effective inverse mass of `b` along unit direction `u` — the DOF mask
/// makes locked axes immovable, mass <= 0 acts as an infinite mass.
DSMC_HD inline float inv_mass_dir(const ImmersedBody& b, const float u[3]) {
    if (b.mass <= 0.f) return 0.f;
    const float w = u[0]*u[0]*b.free_t[0] + u[1]*u[1]*b.free_t[1] +
                    u[2]*u[2]*b.free_t[2];
    return w / b.mass;
}

/// Rotational part of the tangential effective inverse mass: a tangential
/// contact impulse spins a round body about lever x t, gaining surface
/// speed j_t*r^2/I.  Isotropic-inertia approximation (exact for
/// sphere/circle) gated by the mean rotation mask.
DSMC_HD inline float inv_mass_rot(const ImmersedBody& b) {
    if (b.mass <= 0.f || b.inertia[0] <= 0.f) return 0.f;
    const float fr = (b.free_r[0] + b.free_r[1] + b.free_r[2]) / 3.f;
    return fr * b.max_axis * b.max_axis / b.inertia[0];
}

/// Contact test between two round bodies.  Circles are z-extruded
/// cylinders so any pair involving a circle is measured in the xy plane.
/// Optional `period[3]` (>0 on periodic axes) folds the separation through
/// the minimum-image convention so pairs straddling a periodic boundary
/// collide seamlessly.  On hit: n = unit normal A->B (minimum image),
/// depth = penetration > 0, xc = mean contact point in A's image frame.
DSMC_HD inline bool contact_pair(const ImmersedBody& A,
                                 const ImmersedBody& B,
                                 float n[3], float& depth, float xc[3],
                                 const float* period = nullptr) {
    const bool planar = static_cast<SurfaceShape>(A.shape) == SurfaceShape::Circle ||
                        static_cast<SurfaceShape>(B.shape) == SurfaceShape::Circle;
    float d[3] = {B.center[0] - A.center[0], B.center[1] - A.center[1],
                  B.center[2] - A.center[2]};
    if (period) {
        for (int k = 0; k < 3; ++k)
            if (period[k] > 0.f)
                d[k] -= roundf(d[k] / period[k]) * period[k];
    }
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
/// Levers are evaluated along +/-n from each body's own radius so
/// periodic-image contacts (where B.center differs by a box period from
/// xc) never pick up a box-length lever arm.
DSMC_HD inline void resolve_pair(ImmersedBody& A, ImmersedBody& B,
                                 const float n[3], float depth,
                                 const float xc[3]) {
    (void)xc;
    const float sA = A.max_axis - 0.5f * depth;
    const float sB = B.max_axis - 0.5f * depth;
    const float lA[3] = { n[0]*sA,  n[1]*sA,  n[2]*sA};
    const float lB[3] = {-n[0]*sB, -n[1]*sB, -n[2]*sB};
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
DSMC_HD inline bool contact_wall(const ImmersedBody& b, int face,
                                 float lo, float hi,
                                 float n[3], float& depth, float xc[3]) {
    if (!round(b)) return false;
    const int ax = face / 2, side = face & 1;
    if (static_cast<SurfaceShape>(b.shape) == SurfaceShape::Circle && ax == 2)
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
DSMC_HD inline void resolve_wall(ImmersedBody& b, int ax, int side,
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

// -------------------------------------------------- internal conduction --

/// Locate the conduction boundary face under body-local point `l`.
/// Scans the 3x3x3 face-bucket voxel neighbourhood around `l`; each
/// candidate is tested by projecting `l` onto the face plane and reading
/// its barycentric coords.  Returns the face index and writes w[3] (the
/// projected point's shape weights — mildly negative entries are allowed,
/// they stay exact for points on edges shared by adjacent faces), or -1
/// when no candidate is near.  Used for BOTH the emission temperature
/// and the deposition ledger so the two are always consistent.
DSMC_HD inline int cond_face_at(const ImmersedBody& b, const float l[3],
                                float w[3]) {
    int cv[3];
    for (int d = 0; d < 3; ++d) {
        cv[d] = static_cast<int>(
            (l[d] - b.cond_fvox_lo[d]) / b.cond_fvox_dx);
        cv[d] = cv[d] < 0 ? 0 : (cv[d] >= b.cond_fvox_n[d]
                                     ? b.cond_fvox_n[d] - 1 : cv[d]);
    }
    int best = -1;
    float best_score = -1e30f;        // maximize min-barycentric
    float best_w[3] = {0.f, 0.f, 0.f};
    const int vn[3] = {b.cond_fvox_n[0], b.cond_fvox_n[1],
                       b.cond_fvox_n[2]};
    for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
        const int ix = cv[0]+dx, iy = cv[1]+dy, iz = cv[2]+dz;
        if (ix < 0 || iy < 0 || iz < 0 ||
            ix >= vn[0] || iy >= vn[1] || iz >= vn[2]) continue;
        const int vox = ix + vn[0] * (iy + vn[1] * iz);
        for (int q = b.cond_fvox_off[vox]; q < b.cond_fvox_off[vox+1];
             ++q) {
            const int f = b.cond_fvox_list[q];
            const float* a = b.cond_nodes + 3*b.cond_bfaces[3*f+0];
            const float* c1 = b.cond_nodes + 3*b.cond_bfaces[3*f+1];
            const float* c2 = b.cond_nodes + 3*b.cond_bfaces[3*f+2];
            const float e1[3] = {c1[0]-a[0], c1[1]-a[1], c1[2]-a[2]};
            const float e2[3] = {c2[0]-a[0], c2[1]-a[1], c2[2]-a[2]};
            const float tv[3] = {l[0]-a[0], l[1]-a[1], l[2]-a[2]};
            // barycentric via dot-product solve (point need not be on
            // the plane — the solve projects it implicitly)
            const float d11 = e1[0]*e1[0]+e1[1]*e1[1]+e1[2]*e1[2];
            const float d12 = e1[0]*e2[0]+e1[1]*e2[1]+e1[2]*e2[2];
            const float d22 = e2[0]*e2[0]+e2[1]*e2[1]+e2[2]*e2[2];
            const float t1  = tv[0]*e1[0]+tv[1]*e1[1]+tv[2]*e1[2];
            const float t2  = tv[0]*e2[0]+tv[1]*e2[1]+tv[2]*e2[2];
            const float det = d11*d22 - d12*d12;
            if (det <= 1e-30f * d11 * d22) continue;   // degenerate face
            const float u  = (t1*d22 - t2*d12) / det;
            const float vv = (t2*d11 - t1*d12) / det;
            const float ww = 1.f - u - vv;
            const float score = fminf(ww, fminf(u, vv));
            if (score > best_score) {
                best_score = score;
                best = f;
                best_w[0] = ww; best_w[1] = u; best_w[2] = vv;
            }
        }
    }
    if (best < 0 || best_score < -0.5f) return -1;   // nothing nearby
    w[0] = best_w[0]; w[1] = best_w[1]; w[2] = best_w[2];
    return best;
}

/// Locate the conduction boundary EDGE under body-local point `l`
/// (2-D meshes): project l onto each candidate segment in xy, score by
/// |clamped-param distance| + normalised perpendicular distance, return
/// the best edge's weights w = {1-t, t, 0} or -1 when nothing is near.
DSMC_HD inline int cond_edge_at(const ImmersedBody& b, const float l[3],
                                float w[3]) {
    int cv[3];
    for (int d = 0; d < 3; ++d) {
        cv[d] = static_cast<int>(
            (l[d] - b.cond_fvox_lo[d]) / b.cond_fvox_dx);
        cv[d] = cv[d] < 0 ? 0 : (cv[d] >= b.cond_fvox_n[d]
                                     ? b.cond_fvox_n[d] - 1 : cv[d]);
    }
    int best = -1;
    float best_score = -1e30f;
    float best_t = 0.5f;
    const int vn[3] = {b.cond_fvox_n[0], b.cond_fvox_n[1],
                       b.cond_fvox_n[2]};
    for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
        const int ix = cv[0]+dx, iy = cv[1]+dy, iz = cv[2]+dz;
        if (ix < 0 || iy < 0 || iz < 0 ||
            ix >= vn[0] || iy >= vn[1] || iz >= vn[2]) continue;
        const int vox = ix + vn[0] * (iy + vn[1] * iz);
        for (int q = b.cond_fvox_off[vox]; q < b.cond_fvox_off[vox+1];
             ++q) {
            const int f = b.cond_fvox_list[q];
            const float* a = b.cond_nodes + 3*b.cond_bfaces[2*f+0];
            const float* c = b.cond_nodes + 3*b.cond_bfaces[2*f+1];
            const float ex = c[0]-a[0], ey = c[1]-a[1];
            const float e2 = ex*ex + ey*ey;
            if (e2 <= 1e-30f) continue;
            const float t = ((l[0]-a[0])*ex + (l[1]-a[1])*ey) / e2;
            const float tc = fminf(fmaxf(t, 0.f), 1.f);
            // perpendicular distance of l from the (clamped) point
            const float px = a[0] + tc*ex - l[0];
            const float py = a[1] + tc*ey - l[1];
            const float score = -(fabsf(t - tc) +
                sqrtf(px*px + py*py) / b.cond_fvox_dx);
            if (score > best_score) {
                best_score = score; best = f; best_t = tc;
            }
        }
    }
    if (best < 0 || best_score < -1.5f) return -1;   // nothing near
    w[0] = 1.f - best_t; w[1] = best_t; w[2] = 0.f;
    return best;
}

/// Interpolated nodal temperature on cond boundary element `f`
/// (dim nodes: 3 for a face, 2 for an edge) at weights w.
DSMC_HD inline float cond_face_T(const ImmersedBody& b, int f,
                                 const float w[3]) {
    const int* n = b.cond_bfaces + b.cond_dim * f;
    float T = 0.f;
    for (int i = 0; i < static_cast<int>(b.cond_dim); ++i)
        T += w[i] * b.cond_T[n[i]];
    return fmaxf(T, 1.f);
}

/// Surface temperature at body-local point `l` for a conductive body:
/// barycentric interpolation of the containing boundary face's nodal
/// temperatures, clamped to a physical floor.  Falls back to the scalar
/// body.T when the point finds no face (numerical edge case).
DSMC_HD inline float cond_surf_T(const ImmersedBody& b, const float l[3],
                                 float w[3]) {
    const int f = (b.cond_dim == 2) ? cond_edge_at(b, l, w)
                                    : cond_face_at(b, l, w);
    return f < 0 ? b.T : cond_face_T(b, f, w);
}

/// Deposit net gas->solid energy `dE` [J] at body-local point `l`
/// (barycentric distribution onto the containing element's dim nodes).
/// `w`/`face` are the values returned by cond_face_at — pass face<0 to
/// no-op.  Atomic adds: nnode entries spread contention.
DSMC_HD inline void cond_deposit(const ImmersedBody& b, int face,
                                 const float w[3], double dE) {
#if defined(__CUDA_ARCH__)
    if (face < 0 || !b.cond_q) return;
    const int* n = b.cond_bfaces + b.cond_dim * face;
    for (int i = 0; i < static_cast<int>(b.cond_dim); ++i)
        atomicAdd(b.cond_q + n[i], static_cast<double>(w[i]) * dE);
#else
    (void)b; (void)face; (void)w; (void)dE;   // host never deposits
#endif
}

} // namespace surf
} // namespace dsmc
