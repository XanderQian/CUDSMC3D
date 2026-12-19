#pragma once
// Host-side STL mesh -> narrow-band SDF + per-voxel triangle lists.
//
// An STL body is stored in a body-LOCAL frame recentred so the mesh AABB
// centre is the origin (`AnalyticBody.center` then places that centre in
// the world).  The SDF is a node-centred grid padded >=1 voxel around the
// mesh AABB; each voxel between nodes carries a CSR list of overlapping
// triangles used by the device-side DDA + Möller–Trumbore ray query.
//
// Sign comes from +x ray parity through the voxel tri lists (requires a
// watertight mesh — small gaps only corrupt the nodes immediately behind
// them, not the whole field).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "geometry/ImmersedBody.hpp"

namespace dsmc::surf {

struct TriangulatedSurface {
    std::vector<float> tris;        // 9*ntris vertex coords, local frame
    int ntris = 0;
    int   n[3]{};                   // SDF node counts per axis
    float lo[3]{};                  // local coords of node (0,0,0)
    float dx = 0.f;                 // node spacing [m]
    std::vector<float> sdf;         // n0*n1*n2, <0 inside
    std::vector<int> vox_off;       // CSR offsets, size nvox+1
    std::vector<int> vox_tris;      // tri indices per voxel
    float max_axis = 0.f;           // half-diagonal of the mesh AABB

    /// Host trilerp identical to the device `sdf_at` (tests / checks):
    /// off-box points get the clamped-point field + gap distance.
    float level(const float l[3]) const {
        const float hi[3] = {lo[0] + (n[0]-1)*dx, lo[1] + (n[1]-1)*dx,
                             lo[2] + (n[2]-1)*dx};
        float cl[3];
        float db2 = 0.f;
        for (int d = 0; d < 3; ++d) {
            cl[d] = l[d];
            if (l[d] < lo[d]) { db2 += (lo[d]-l[d]) * (lo[d]-l[d]);
                                cl[d] = lo[d]; }
            else if (l[d] > hi[d]) { db2 += (l[d]-hi[d]) * (l[d]-hi[d]);
                                     cl[d] = hi[d]; }
        }
        float g[3]; int iv[3];
        for (int d = 0; d < 3; ++d) {
            g[d] = (cl[d] - lo[d]) / dx;
            iv[d] = static_cast<int>(g[d]);
            if (iv[d] < 0) iv[d] = 0;
            if (iv[d] > n[d]-2) iv[d] = n[d]-2;
            g[d] -= static_cast<float>(iv[d]);
        }
        const int nx = n[0], nxy = n[0]*n[1];
        const int base = iv[0] + nx*(iv[1] + n[1]*iv[2]);
        float acc = 0.f;
        for (int k = 0; k < 2; ++k) {
            const float wz = k ? g[2] : 1.f-g[2];
            for (int j = 0; j < 2; ++j) {
                const float wy = j ? g[1] : 1.f-g[1];
                for (int i = 0; i < 2; ++i) {
                    const float wx = i ? g[0] : 1.f-g[0];
                    acc += sdf[base + i + nx*j + nxy*k] * wx*wy*wz;
                }
            }
        }
        return acc + std::sqrt(db2);
    }
};

// ---------------------------------------------------------------- parse --

/// Read an STL file (binary or ASCII) into a flat 9-float-per-tri array.
/// `scale` is applied to the vertex coordinates.
inline std::vector<float> load_stl(const std::string& path, float scale) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("stl: cannot open '" + path + "'");
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<std::size_t>(sz));
    f.read(buf.data(), sz);

    std::vector<float> tris;
    auto push = [&](const float* v) {
        for (int i = 0; i < 9; ++i) tris.push_back(v[i] * scale);
    };

    bool binary = false;
    if (sz >= 84) {
        std::uint32_t nt;
        std::memcpy(&nt, buf.data() + 80, 4);
        binary = 84 + 50ll * nt == sz;
    }
    if (binary) {
        const char* p = buf.data() + 84;
        const std::uint32_t nt = *reinterpret_cast<const std::uint32_t*>(
            buf.data() + 80);
        tris.reserve(9ll * nt);
        for (std::uint32_t t = 0; t < nt; ++t, p += 50)
            push(reinterpret_cast<const float*>(p + 12));  // skip normal
    } else {
        std::istringstream in(std::string(buf.data(), buf.size()));
        std::string word;
        float v[9]; int nv = 0;
        while (in >> word) {
            if (word == "vertex") {
                float x, y, z;
                in >> x >> y >> z;
                v[nv++] = x; v[nv++] = y; v[nv++] = z;
                if (nv == 9) { push(v); nv = 0; }
            }
        }
        if (tris.empty())
            throw std::runtime_error("stl: '" + path +
                                     "' is neither binary nor ASCII STL");
    }
    return tris;
}

// ------------------------------------------------------- SDF construction --

namespace detail {

/// Squared distance from point p to triangle T (9 floats), classic
/// closest-point-on-triangle in barycentric regions.
inline float point_tri_dist2(const float* T, const float p[3]) {
    const float a[3] = {T[0], T[1], T[2]};
    const float b[3] = {T[3], T[4], T[5]};
    const float c[3] = {T[6], T[7], T[8]};
    const float ab[3] = {b[0]-a[0], b[1]-a[1], b[2]-a[2]};
    const float ac[3] = {c[0]-a[0], c[1]-a[1], c[2]-a[2]};
    const float ap[3] = {p[0]-a[0], p[1]-a[1], p[2]-a[2]};
    const float d1 = ab[0]*ap[0]+ab[1]*ap[1]+ab[2]*ap[2];
    const float d2 = ac[0]*ap[0]+ac[1]*ap[1]+ac[2]*ap[2];
    if (d1 <= 0.f && d2 <= 0.f) return ap[0]*ap[0]+ap[1]*ap[1]+ap[2]*ap[2];
    const float bp[3] = {p[0]-b[0], p[1]-b[1], p[2]-b[2]};
    const float d3 = ab[0]*bp[0]+ab[1]*bp[1]+ab[2]*bp[2];
    const float d4 = ac[0]*bp[0]+ac[1]*bp[1]+ac[2]*bp[2];
    if (d3 >= 0.f && d4 <= d3) return bp[0]*bp[0]+bp[1]*bp[1]+bp[2]*bp[2];
    const float vc = d1*d4 - d3*d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const float t = d1 / (d1 - d3);
        const float q[3] = {a[0]+t*ab[0]-p[0], a[1]+t*ab[1]-p[1],
                            a[2]+t*ab[2]-p[2]};
        return q[0]*q[0]+q[1]*q[1]+q[2]*q[2];
    }
    const float cp[3] = {p[0]-c[0], p[1]-c[1], p[2]-c[2]};
    const float d5 = ab[0]*cp[0]+ab[1]*cp[1]+ab[2]*cp[2];
    const float d6 = ac[0]*cp[0]+ac[1]*cp[1]+ac[2]*cp[2];
    if (d6 >= 0.f && d5 <= d6) return cp[0]*cp[0]+cp[1]*cp[1]+cp[2]*cp[2];
    const float vb = d5*d2 - d1*d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        const float t = d2 / (d2 - d6);
        const float q[3] = {a[0]+t*ac[0]-p[0], a[1]+t*ac[1]-p[1],
                            a[2]+t*ac[2]-p[2]};
        return q[0]*q[0]+q[1]*q[1]+q[2]*q[2];
    }
    const float va = d3*d6 - d5*d4;
    if (va <= 0.f && d4-d3 >= 0.f && d5-d6 >= 0.f) {
        const float t = (d4-d3) / ((d4-d3) + (d5-d6));
        const float q[3] = {b[0]+t*(c[0]-b[0])-p[0],
                            b[1]+t*(c[1]-b[1])-p[1],
                            b[2]+t*(c[2]-b[2])-p[2]};
        return q[0]*q[0]+q[1]*q[1]+q[2]*q[2];
    }
    // inside the face region: squared distance to the tri plane.
    // n = ab x ac is unnormalized; dist^2 = (ap.n)^2 / |n|^2 = s^2 * |n|^2
    const float n0 = ab[1]*ac[2]-ab[2]*ac[1];
    const float n1 = ab[2]*ac[0]-ab[0]*ac[2];
    const float n2 = ab[0]*ac[1]-ab[1]*ac[0];
    const float nl = n0*n0+n1*n1+n2*n2;
    if (nl <= 0.f) return 0.f;                  // degenerate tri
    const float s = (ap[0]*n0+ap[1]*n1+ap[2]*n2);
    return s * s / nl;
}

/// Möller–Trumbore ray/triangle test with barycentric u,v and parametric t
/// exposed — used by the parity signer to detect edge/vertex crossings.
inline bool tri_hit_uv(const float* T, const float o[3], const float d[3],
                       float& u, float& v, float& t) {
    const float e1[3] = {T[3]-T[0], T[4]-T[1], T[5]-T[2]};
    const float e2[3] = {T[6]-T[0], T[7]-T[1], T[8]-T[2]};
    const float px = d[1]*e2[2] - d[2]*e2[1];
    const float py = d[2]*e2[0] - d[0]*e2[2];
    const float pz = d[0]*e2[1] - d[1]*e2[0];
    const float det = e1[0]*px + e1[1]*py + e1[2]*pz;
    const float scale2 = (e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]) *
                         (px*px + py*py + pz*pz);
    if (det * det <= 1e-16f * scale2) return false;
    const float inv = 1.f / det;
    const float tv[3] = {o[0]-T[0], o[1]-T[1], o[2]-T[2]};
    u = (tv[0]*px + tv[1]*py + tv[2]*pz) * inv;
    if (u < -1e-6f || u > 1.f + 1e-6f) return false;
    const float qx = tv[1]*e1[2] - tv[2]*e1[1];
    const float qy = tv[2]*e1[0] - tv[0]*e1[2];
    const float qz = tv[0]*e1[1] - tv[1]*e1[0];
    v = (d[0]*qx + d[1]*qy + d[2]*qz) * inv;
    if (v < -1e-6f || u + v > 1.f + 1e-6f) return false;
    t = (e2[0]*qx + e2[1]*qy + e2[2]*qz) * inv;
    return true;
}

} // namespace detail

/// Build the body-local SDF + voxel tri lists from a flat triangle soup
/// (9 floats per tri, recentred internally so the AABB centre = origin).
/// `dx` is the SDF node spacing in metres (typically ~0.5 * gas dx).
inline TriangulatedSurface build_sdf(std::vector<float> tris, float dx) {
    TriangulatedSurface m;
    if (tris.size() % 9 != 0 || tris.empty())
        throw std::runtime_error("stl: triangle soup must be 9*N floats");
    m.ntris = static_cast<int>(tris.size() / 9);
    if (dx <= 0.f) throw std::runtime_error("stl: sdf_dx must be > 0");

    // AABB -> recentre to its centre, pad the SDF box by one voxel
    float alo[3] = {1e30f,1e30f,1e30f}, ahi[3] = {-1e30f,-1e30f,-1e30f};
    for (int t = 0; t < m.ntris; ++t)
        for (int v = 0; v < 3; ++v)
            for (int d = 0; d < 3; ++d) {
                const float x = tris[9*t + 3*v + d];
                if (x < alo[d]) alo[d] = x;
                if (x > ahi[d]) ahi[d] = x;
            }
    for (int t = 0; t < m.ntris; ++t)
        for (int v = 0; v < 3; ++v)
            for (int d = 0; d < 3; ++d)
                tris[9*t + 3*v + d] -= 0.5f * (alo[d] + ahi[d]);
    m.tris = std::move(tris);

    m.dx = dx;
    int mx[3];
    float half = 0.f;
    for (int d = 0; d < 3; ++d) {
        const float e = ahi[d] - alo[d];
        half += e * e;
        mx[d] = static_cast<int>(std::ceil(e / dx)) + 2;   // voxels
        m.n[d] = mx[d] + 1;                                // nodes
        m.lo[d] = -0.5f * e - dx;
    }
    m.max_axis = 0.5f * std::sqrt(half);
    const int nvox = mx[0] * mx[1] * mx[2];

    // ---- per-voxel triangle lists (tri AABB overlaps voxel) -------------
    std::vector<std::vector<int>> per(static_cast<std::size_t>(nvox));
    for (int t = 0; t < m.ntris; ++t) {
        float tlo[3], thi[3];
        for (int d = 0; d < 3; ++d) {
            tlo[d] = std::min({m.tris[9*t+d], m.tris[9*t+3+d],
                               m.tris[9*t+6+d]}) - 1e-6f*dx;
            thi[d] = std::max({m.tris[9*t+d], m.tris[9*t+3+d],
                               m.tris[9*t+6+d]}) + 1e-6f*dx;
        }
        int ilo[3], ihi[3];
        for (int d = 0; d < 3; ++d) {
            ilo[d] = std::max(0, static_cast<int>(
                (tlo[d]-m.lo[d])/dx));
            ihi[d] = std::min(mx[d]-1, static_cast<int>(
                (thi[d]-m.lo[d])/dx));
        }
        for (int k = ilo[2]; k <= ihi[2]; ++k)
            for (int j = ilo[1]; j <= ihi[1]; ++j)
                for (int i = ilo[0]; i <= ihi[0]; ++i)
                    per[static_cast<std::size_t>(
                        i + mx[0]*(j + mx[1]*k))].push_back(t);
    }
    m.vox_off.assign(static_cast<std::size_t>(nvox) + 1, 0);
    for (int v = 0; v < nvox; ++v)
        m.vox_off[v+1] = m.vox_off[v] +
            static_cast<int>(per[static_cast<std::size_t>(v)].size());
    m.vox_tris.reserve(m.vox_off.back());
    for (int v = 0; v < nvox; ++v)
        for (int t : per[static_cast<std::size_t>(v)])
            m.vox_tris.push_back(t);

    // ---- band mask: voxels within 2 of a triangle voxel ------------------
    std::vector<std::uint8_t> band(static_cast<std::size_t>(nvox), 0);
    for (int v = 0; v < nvox; ++v) {
        if (per[static_cast<std::size_t>(v)].empty()) continue;
        const int i = v % mx[0], j = (v / mx[0]) % mx[1], k = v / (mx[0]*mx[1]);
        for (int dk = -2; dk <= 2; ++dk)
            for (int dj = -2; dj <= 2; ++dj)
                for (int di = -2; di <= 2; ++di) {
                    const int a = i+di, b = j+dj, c = k+dk;
                    if (a<0||b<0||c<0||a>=mx[0]||b>=mx[1]||c>=mx[2]) continue;
                    band[static_cast<std::size_t>(
                        a + mx[0]*(b + mx[1]*c))] = 1;
                }
    }

    // ---- unsigned distance (band nodes) + parity sign --------------------
    const int nx = m.n[0], ny = m.n[1], nz = m.n[2];
    m.sdf.assign(static_cast<std::size_t>(nx)*ny*nz, 2.f*dx);
    std::vector<int> stamp(static_cast<std::size_t>(m.ntris), -1);
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const float p[3] = {m.lo[0] + i*dx, m.lo[1] + j*dx,
                                    m.lo[2] + k*dx};
                // distance: symmetric 4x4x4 voxel neighbourhood [i-2 .. i+1]
                // covers the full [-2*dx, +2*dx]^3 box around node (i,j,k).
                const int vi = std::min(i, mx[0]-1),
                          vj = std::min(j, mx[1]-1),
                          vk = std::min(k, mx[2]-1);
                float d2 = 4.f*dx*dx;                    // clamp 2dx
                if (band[static_cast<std::size_t>(
                        vi + mx[0]*(vj + mx[1]*vk))]) {
                    for (int dk = -2; dk <= 1; ++dk)
                        for (int dj = -2; dj <= 1; ++dj)
                            for (int di = -2; di <= 1; ++di) {
                                const int a=i+di, b=j+dj, c=k+dk;
                                if (a<0||b<0||c<0||a>=mx[0]||b>=mx[1]||
                                    c>=mx[2]) continue;
                                const int vv = a + mx[0]*(b + mx[1]*c);
                                for (int q = m.vox_off[vv];
                                     q < m.vox_off[vv+1]; ++q)
                                    d2 = std::min(d2,
                                        detail::point_tri_dist2(
                                            m.tris.data() +
                                                9*m.vox_tris[q], p));
                            }
                }
                // sign: ray parity.  A hit on a shared edge/vertex counts
                // twice (both adjacent tris report it), so retry with a
                // deterministic jitter until every hit is interior.
                // Shift the ray origin by a tiny irrational fraction of dx
                // so axis-aligned node rows never land squarely on coplanar
                // edges, and scan the symmetric 4x4 (j-2..j+1, k-2..k+1)
                // voxel slab from a = max(0, i-1) so triangles touching the
                // node plane x = p[0] from either side are never missed.
                int crossings = -1;
                const float o[3] = {p[0] + 1.13e-5f * dx,
                                    p[1] + 1.71e-5f * dx,
                                    p[2] + 2.39e-5f * dx};
                const float t_exit = 4.f * (ahi[0] - alo[0] + 4.f*dx);
                const float slope = 0.2f / static_cast<float>(std::max(mx[0], 4));
                const int id = i + nx*(j + ny*k);
                const int a_start = std::max(0, i - 1);
                for (int att = 0; att < 8 && crossings < 0; ++att) {
                    const float sy = (att & 1) ? -1.f : 1.f;
                    const float sz = (att & 2) ? -1.f : 1.f;
                    float dvec[3] = {1.f,
                                     sy * slope * static_cast<float>(att) * 0.37f,
                                     sz * slope * static_cast<float>(att) * 0.29f};
                    const float dm = std::sqrt(dvec[0]*dvec[0] +
                        dvec[1]*dvec[1] + dvec[2]*dvec[2]);
                    for (int dd = 0; dd < 3; ++dd) dvec[dd] /= dm;
                    int n_cross = 0; bool edge_on = false;
                    std::fill(stamp.begin(), stamp.end(), -1);
                    for (int dk = -2; dk <= 1 && !edge_on; ++dk)
                     for (int dj = -2; dj <= 1 && !edge_on; ++dj) {
                        const int bj = j + dj, bk = k + dk;
                        if (bj < 0 || bk < 0 || bj >= mx[1] || bk >= mx[2])
                            continue;
                        for (int a = a_start; a < mx[0]; ++a) {
                            const int vv = a + mx[0]*(bj + mx[1]*bk);
                            for (int q = m.vox_off[vv];
                                 q < m.vox_off[vv+1]; ++q) {
                            const int t = m.vox_tris[q];
                            if (stamp[static_cast<std::size_t>(t)] == id)
                                continue;
                            stamp[static_cast<std::size_t>(t)] = id;
                            float u, v, th;
                            if (detail::tri_hit_uv(m.tris.data() + 9*t,
                                                   o, dvec, u, v, th) &&
                                th > 1e-6f * dx && th < t_exit) {
                                if (u < 1e-5f || v < 1e-5f ||
                                    u + v > 1.f - 1e-5f) {
                                    edge_on = true; break;   // ambiguous
                                }
                                ++n_cross;
                            }
                        }
                     }
                    }
                    if (!edge_on) crossings = n_cross;
                }
                if (crossings < 0) crossings = 0;   // give up -> outside
                const float sgn = (crossings & 1) ? -1.f : 1.f;
                m.sdf[static_cast<std::size_t>(i + nx*(j + ny*k))] =
                    sgn * std::sqrt(d2);
            }
    return m;
}

} // namespace dsmc::surf
