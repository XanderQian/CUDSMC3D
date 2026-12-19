// surf/cond_mesh.cpp — Gmsh .msh parsing, P1 tet assembly, CG solve.
#include "geometry/ThermalConductionMesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace dsmc::surf {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& what) {
    throw std::runtime_error("cond_mesh '" + path + "': " + what);
}

/// Skip to the line after "$Section" and return it trimmed.
std::string read_section(std::ifstream& f, const char* name,
                         const std::string& path) {
    std::string line;
    while (std::getline(f, line))
        if (line.rfind(name, 0) == 0) return line;
    fail(path, std::string("missing section ") + name);
}

// ------------------------------------------------------------ gmsh v4 --
void parse_nodes_v4(std::ifstream& f, ThermalConductionMesh& m, const std::string& path,
                    std::unordered_map<long long, int>& tag2idx) {
    std::size_t nblocks = 0, nnodes = 0;
    {
        long long lo = 0, hi = 0;
        f >> nblocks >> nnodes >> lo >> hi;
    }
    m.nodes.resize(3 * nnodes);
    tag2idx.reserve(nnodes);
    std::size_t cursor = 0;
    for (std::size_t b = 0; b < nblocks; ++b) {
        int edim = 0, etag = 0, param = 0;
        std::size_t nblk = 0;
        f >> edim >> etag >> param >> nblk;
        std::vector<long long> tags(nblk);
        for (auto& t : tags) f >> t;
        for (std::size_t i = 0; i < nblk; ++i) {
            double x = 0, y = 0, z = 0;
            f >> x >> y >> z;
            for (int p = 0; p < param; ++p) { double u; f >> u; }
            m.nodes[3 * cursor + 0] = static_cast<float>(x);
            m.nodes[3 * cursor + 1] = static_cast<float>(y);
            m.nodes[3 * cursor + 2] = static_cast<float>(z);
            tag2idx[tags[i]] = static_cast<int>(cursor);
            ++cursor;
        }
    }
    if (cursor != nnodes) fail(path, "$Nodes block count mismatch");
}

void parse_elems_v4(std::ifstream& f, ThermalConductionMesh& m, const std::string& path,
                    const std::unordered_map<long long, int>& tag2idx) {
    std::size_t nblocks = 0, nelem = 0;
    {
        long long lo = 0, hi = 0;
        f >> nblocks >> nelem >> lo >> hi;
    }
    auto remap = [&](long long t) {
        const auto it = tag2idx.find(t);
        if (it == tag2idx.end()) fail(path, "element references unknown node");
        return it->second;
    };
    for (std::size_t b = 0; b < nblocks; ++b) {
        int edim = 0, etag = 0, etype = 0;
        std::size_t nblk = 0;
        f >> edim >> etag >> etype >> nblk;
        for (std::size_t i = 0; i < nblk; ++i) {
            long long etag_id = 0;
            f >> etag_id;
            if (etype == 4) {          // 4-node tet
                for (int k = 0; k < 4; ++k) {
                    long long t; f >> t; m.tets.push_back(remap(t));
                }
            } else if (etype == 2) {   // 3-node triangle
                for (int k = 0; k < 3; ++k) {
                    long long t; f >> t; m.bfaces.push_back(remap(t));
                }
            } else if (etype == 1) {   // 2-node line (2-D boundary)
                for (int k = 0; k < 2; ++k) {
                    long long t; f >> t; m.lines.push_back(remap(t));
                }
            } else {
                // unknown element type: skip its nodes.  Gmsh node counts
                // per type — only a handful are needed for skipping.
                static const std::unordered_map<int, int> nn = {
                    {1,2},{3,3},{4,4},{5,6},{6,6},{7,5},{8,3},{9,6},
                    {10,9},{11,10},{15,1},{16,8},{17,10},{18,15},
                    {19,18},{20,9},{21,10},{26,6},{29,27},{36,18},
                    {37,24},{38,30},{92,64},{93,125}};
                const auto it = nn.find(etype);
                if (it == nn.end())
                    fail(path, "unsupported element type " +
                               std::to_string(etype));
                for (int k = 0; k < it->second; ++k) { long long t; f >> t; }
            }
        }
    }
}

// ---------------------------------------------------------- gmsh v2.2 --
void parse_nodes_v2(std::ifstream& f, ThermalConductionMesh& m, const std::string& path,
                    std::unordered_map<long long, int>& tag2idx) {
    std::size_t nnodes = 0;
    f >> nnodes;
    m.nodes.resize(3 * nnodes);
    tag2idx.reserve(nnodes);
    for (std::size_t i = 0; i < nnodes; ++i) {
        long long t = 0;
        double x = 0, y = 0, z = 0;
        f >> t >> x >> y >> z;
        m.nodes[3 * i + 0] = static_cast<float>(x);
        m.nodes[3 * i + 1] = static_cast<float>(y);
        m.nodes[3 * i + 2] = static_cast<float>(z);
        tag2idx[t] = static_cast<int>(i);
    }
}

void parse_elems_v2(std::ifstream& f, ThermalConductionMesh& m, const std::string& path,
                    const std::unordered_map<long long, int>& tag2idx) {
    std::size_t nelem = 0;
    f >> nelem;
    auto remap = [&](long long t) {
        const auto it = tag2idx.find(t);
        if (it == tag2idx.end()) fail(path, "element references unknown node");
        return it->second;
    };
    for (std::size_t i = 0; i < nelem; ++i) {
        long long etag = 0;
        int etype = 0, ntags = 0;
        f >> etag >> etype >> ntags;
        for (int k = 0; k < ntags; ++k) { long long t; f >> t; }
        const int nn = (etype == 4) ? 4 : (etype == 2) ? 3
                     : (etype == 1) ? 2 : 0;
        if (etype == 4)
            for (int k = 0; k < nn; ++k) {
                long long t; f >> t; m.tets.push_back(remap(t));
            }
        else if (etype == 2)
            for (int k = 0; k < nn; ++k) {
                long long t; f >> t; m.bfaces.push_back(remap(t));
            }
        else if (etype == 1)
            for (int k = 0; k < nn; ++k) {
                long long t; f >> t; m.lines.push_back(remap(t));
            }
        else {
            // common types; skip the rest of the line
            static const std::unordered_map<int, int> cnt = {
                {1,2},{3,3},{15,1},{8,3},{9,6},{10,9},{11,10},
                {5,6},{6,6},{7,5},{16,8},{17,10},{18,15},{19,18},
                {20,9},{21,10},{26,6},{29,27},{36,18},{37,24},
                {38,30},{92,64},{93,125}};
            const auto it = cnt.find(etype);
            if (it == cnt.end())
                fail(path, "unsupported element type " +
                           std::to_string(etype));
            for (int k = 0; k < it->second; ++k) { long long t; f >> t; }
        }
    }
}

} // namespace

ThermalConductionMesh load_cond_gmsh(const std::string& path) {
    std::ifstream f(path);
    if (!f) fail(path, "cannot open");
    ThermalConductionMesh m;
    read_section(f, "$MeshFormat", path);
    std::string ver, ftype;
    int dsize = 0;
    f >> ver >> ftype >> dsize;
    if (ftype != "0") fail(path, "only ASCII .msh supported (ftype " +
                               ftype + ")");
    std::unordered_map<long long, int> tag2idx;
    const bool v4 = ver.size() >= 1 && ver[0] == '4';
    read_section(f, "$Nodes", path);
    if (v4) parse_nodes_v4(f, m, path, tag2idx);
    else    parse_nodes_v2(f, m, path, tag2idx);
    read_section(f, "$Elements", path);
    if (v4) parse_elems_v4(f, m, path, tag2idx);
    else    parse_elems_v2(f, m, path, tag2idx);
    if (m.tets.empty() && !m.bfaces.empty() && !m.lines.empty()) {
        // no tets but triangles + lines: a 2-D mesh — triangles are the
        // interior elements, lines the boundary edges
        m.dim = 2;
        m.tets   = m.bfaces;    // 3 ints per element
        m.bfaces = m.lines;     // 2 ints per boundary edge
    }
    if (m.tets.empty())  fail(path, "no tetrahedra (type 4) or "
                                  "triangles (type 2) found");
    if (m.bfaces.empty()) fail(path, "no boundary elements "
                                   "(type 2 tris / type 1 lines)");
    return m;
}

// ------------------------------------------------------------ assembly --
namespace {

/// Signed tet volume from 4 vertices (x0..x3, 3 floats each).
double tet_vol(const float* p) {
    const double e1[3] = {p[3]-p[0],  p[4]-p[1],  p[5]-p[2]};
    const double e2[3] = {p[6]-p[0],  p[7]-p[1],  p[8]-p[2]};
    const double e3[3] = {p[9]-p[0],  p[10]-p[1], p[11]-p[2]};
    return std::abs(e1[0]*(e2[1]*e3[2] - e2[2]*e3[1]) -
                    e1[1]*(e2[0]*e3[2] - e2[2]*e3[0]) +
                    e1[2]*(e2[0]*e3[1] - e2[1]*e3[0])) / 6.0;
}

/// Gradients of the 4 P1 shape functions on tet (p = 12 coords).
/// grad N_i = b_i:  [b1 b2 b3] = -inv(J)^T e, b0 = -(b1+b2+b3) with
/// columns of J = (x1-x0, x2-x0, x3-x0).
void tet_grads(const float* p, double g[4][3], double& vol) {
    const double j[3][3] = {{p[3]-p[0], p[6]-p[0],  p[9]-p[0]},
                            {p[4]-p[1], p[7]-p[1],  p[10]-p[1]},
                            {p[5]-p[2], p[8]-p[2],  p[11]-p[2]}};
    const double det =
        j[0][0]*(j[1][1]*j[2][2] - j[1][2]*j[2][1]) -
        j[0][1]*(j[1][0]*j[2][2] - j[1][2]*j[2][0]) +
        j[0][2]*(j[1][0]*j[2][1] - j[1][1]*j[2][0]);
    vol = std::abs(det) / 6.0;
    // grad of barycentric coord i (i=1..3) = row i of J^{-T}; equivalently
    // inv(J) rows give dN_i/dx_j.  Compute via adjugate: inv(J)_ij =
    // adj(J)_ij / det — but we need J^{-T} rows = adj(J)^T rows / det.
    const double adj[3][3] = {
        { j[1][1]*j[2][2] - j[1][2]*j[2][1],
          j[0][2]*j[2][1] - j[0][1]*j[2][2],
          j[0][1]*j[1][2] - j[0][2]*j[1][1] },
        { j[1][2]*j[2][0] - j[1][0]*j[2][2],
          j[0][0]*j[2][2] - j[0][2]*j[2][0],
          j[0][2]*j[1][0] - j[0][0]*j[1][2] },
        { j[1][0]*j[2][1] - j[1][1]*j[2][0],
          j[0][1]*j[2][0] - j[0][0]*j[2][1],
          j[0][0]*j[1][1] - j[0][1]*j[1][0] }};
    // J^{-T} = adj(J)^T / det ... careful: inv(J) = adj(J)/det with
    // adj the adjugate (transpose of cofactor).  The matrix above IS the
    // adjugate already arranged so that adj[i][j] = cofactor of J[j][i].
    for (int i = 0; i < 3; ++i)
        for (int d = 0; d < 3; ++d)
            g[i + 1][d] = adj[i][d] / det;
    for (int d = 0; d < 3; ++d)
        g[0][d] = -(g[1][d] + g[2][d] + g[3][d]);
}

/// P1 triangle shape gradients (xy plane) + signed*2 area via det.
void tri_grads(const float* p, double g[3][3], double& area) {
    const double det =
        (p[3]-p[0])*(p[7]-p[1]) - (p[6]-p[0])*(p[4]-p[1]);
    area = std::abs(det) * 0.5;
    g[0][0] = (p[4]-p[7]) / det;  g[0][1] = (p[6]-p[3]) / det;
    g[1][0] = (p[7]-p[1]) / det;  g[1][1] = (p[0]-p[6]) / det;
    g[2][0] = (p[1]-p[4]) / det;  g[2][1] = (p[3]-p[0]) / det;
    for (int i = 0; i < 3; ++i) g[i][2] = 0.0;
}

} // namespace

void assemble_cond(ThermalConductionMesh& m, double kappa, double rho, double cp,
                   double fvox_dx) {
    // ---- compact: drop nodes not referenced by any element --------------
    // Gmsh writes entity nodes (arc endpoints, geometry points, ghost
    // nodes) that are not part of the volume/surface connectivity; a
    // node with zero lumped mass would singular the Jacobi solve.
    {
        const int nn0 = m.nnode();
        std::vector<char> used(nn0, 0);
        for (int t : m.tets) used[t] = 1;
        std::vector<int> remap(nn0, -1);
        std::vector<float> compact;
        compact.reserve(m.nodes.size());
        for (int i = 0; i < nn0; ++i) {
            if (!used[i]) continue;
            remap[i] = static_cast<int>(compact.size() / 3);
            compact.insert(compact.end(), m.nodes.begin() + 3 * i,
                           m.nodes.begin() + 3 * i + 3);
        }
        if (compact.size() != m.nodes.size()) {
            for (int& t : m.tets) t = remap[t];
            std::vector<int> faces;
            faces.reserve(m.bfaces.size());
            for (int f = 0; f < m.nface(); ++f) {
                bool ok = true;
                for (int k = 0; k < m.dim; ++k)
                    ok &= remap[m.bfaces[m.dim * f + k]] >= 0;
                if (!ok) continue;   // boundary elem on a dropped node
                for (int k = 0; k < m.dim; ++k)
                    faces.push_back(remap[m.bfaces[m.dim * f + k]]);
            }
            m.nodes  = std::move(compact);
            m.bfaces = std::move(faces);
        }
    }

    const int n = m.nnode();
    m.kappa  = kappa;
    m.rho_cp = rho * cp;
    m.lumpM.assign(n, 0.0);
    m.volume = 0.0;

    // ---- accumulate element contributions --------------------------------
    std::vector<std::vector<std::pair<int, double>>> rows(n);

    const int npe = m.dim + 1;          // nodes per element
    for (int t = 0; t < m.nelem(); ++t) {
        const int* c = &m.tets[npe * t];
        float pp[12];
        for (int i = 0; i < npe; ++i)
            for (int d = 0; d < 3; ++d)
                pp[3 * i + d] = m.nodes[3 * c[i] + d];
        double g[4][3] = {}, vol = 0.0, mv = 0.0, kf = 0.0;
        if (m.dim == 3) {
            tet_grads(pp, g, vol);
            mv = m.rho_cp * vol * 0.25;
            kf = kappa * vol;
        } else {                        // 2-D triangle, extrude depth
            double a = 0.0;
            tri_grads(pp, g, a);
            vol = a * m.extrude;
            mv = m.rho_cp * vol / 3.0;
            kf = kappa * m.extrude * a;
        }
        if (vol <= 0.0)
            throw std::runtime_error("cond_mesh: degenerate element " +
                                     std::to_string(t));
        m.volume += vol;
        for (int i = 0; i < npe; ++i) {
            m.lumpM[c[i]] += mv;
            for (int j = 0; j < npe; ++j) {
                const double kv = kf *
                    (g[i][0]*g[j][0] + g[i][1]*g[j][1] + g[i][2]*g[j][2]);
                auto& r = rows[c[i]];
                bool found = false;
                for (auto& e : r)
                    if (e.first == c[j]) { e.second += kv; found = true;
                                           break; }
                if (!found) r.push_back({c[j], kv});
            }
        }
    }
    // ---- CSR ---------------------------------------------------------------
    m.k_ptr.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        std::sort(rows[i].begin(), rows[i].end(),
                  [](auto& a, auto& b) { return a.first < b.first; });
        m.k_ptr[i + 1] = m.k_ptr[i] + static_cast<int>(rows[i].size());
    }
    m.k_col.resize(m.k_ptr[n]);
    m.k_val.resize(m.k_ptr[n]);
    for (int i = 0; i < n; ++i)
        for (std::size_t k = 0; k < rows[i].size(); ++k) {
            m.k_col[m.k_ptr[i] + k] = rows[i][k].first;
            m.k_val[m.k_ptr[i] + k] = rows[i][k].second;
        }

    // ---- boundary-face location grid --------------------------------------
    float lo[3] = {m.nodes[0], m.nodes[1], m.nodes[2]};
    float hi[3] = {lo[0], lo[1], lo[2]};
    for (int i = 1; i < n; ++i)
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], m.nodes[3 * i + d]);
            hi[d] = std::max(hi[d], m.nodes[3 * i + d]);
        }
    const float span = std::max({hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]});
    if (fvox_dx <= 0.0) fvox_dx = span / 16.0;
    m.fvox_dx = static_cast<float>(fvox_dx);
    for (int d = 0; d < 3; ++d) {
        m.fvox_lo[d] = lo[d] - m.fvox_dx;      // 1-voxel pad
        m.fvox_n[d] = std::max(2, static_cast<int>(
            std::ceil((hi[d] - lo[d]) / m.fvox_dx)) + 2);
    }
    const int nv = m.fvox_n[0] * m.fvox_n[1] * m.fvox_n[2];
    std::vector<int> cnt(nv + 1, 0);
    auto vox_range = [&](int f, int i0[3], int i1[3]) {
        for (int d = 0; d < 3; ++d) {
            float mn = m.nodes[3 * m.bfaces[m.dim * f] + d], mx = mn;
            for (int k = 1; k < m.dim; ++k) {
                const float v = m.nodes[3 * m.bfaces[m.dim * f + k] + d];
                mn = std::min(mn, v); mx = std::max(mx, v);
            }
            i0[d] = std::clamp(static_cast<int>(std::floor(
                (mn - m.fvox_lo[d]) / m.fvox_dx)), 0, m.fvox_n[d] - 1);
            i1[d] = std::clamp(static_cast<int>(std::floor(
                (mx - m.fvox_lo[d]) / m.fvox_dx)), 0, m.fvox_n[d] - 1);
        }
    };
    int i0[3], i1[3];
    for (int f = 0; f < m.nface(); ++f) {
        vox_range(f, i0, i1);
        for (int z = i0[2]; z <= i1[2]; ++z)
            for (int y = i0[1]; y <= i1[1]; ++y)
                for (int x = i0[0]; x <= i1[0]; ++x)
                    ++cnt[x + m.fvox_n[0] * (y + m.fvox_n[1] * z) + 1];
    }
    m.fvox_off.resize(nv + 1);
    std::partial_sum(cnt.begin(), cnt.end(), m.fvox_off.begin());
    m.fvox_list.resize(m.fvox_off[nv]);
    std::vector<int> cur(m.fvox_off.begin(), m.fvox_off.end() - 1);
    for (int f = 0; f < m.nface(); ++f) {
        vox_range(f, i0, i1);
        for (int z = i0[2]; z <= i1[2]; ++z)
            for (int y = i0[1]; y <= i1[1]; ++y)
                for (int x = i0[0]; x <= i1[0]; ++x) {
                    const int v = x + m.fvox_n[0] * (y + m.fvox_n[1] * z);
                    m.fvox_list[cur[v]++] = f;
                }
    }
}

// --------------------------------------------------------------- solve --
namespace {

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

void spmv(const ThermalConductionMesh& m, const std::vector<double>& x,
          std::vector<double>& y, double inv_dt) {
    const int n = m.nnode();
    for (int i = 0; i < n; ++i) {
        double s = m.lumpM[i] * inv_dt * x[i];
        for (int k = m.k_ptr[i]; k < m.k_ptr[i + 1]; ++k)
            s += m.k_val[k] * x[m.k_col[k]];
        y[i] = s;
    }
}

} // namespace

int cond_solve_step(const ThermalConductionMesh& m, std::vector<double>& T,
                    const std::vector<double>& q, double dt) {
    const int n = m.nnode();
    const double inv_dt = 1.0 / dt;
    // rhs = (M/dt) T + q/dt
    std::vector<double> rhs(n), x(T.begin(), T.end()), r(n), z(n), p(n);
    std::vector<double> Ap(n), D(n);
    for (int i = 0; i < n; ++i) {
        rhs[i] = m.lumpM[i] * inv_dt * T[i] + q[i] * inv_dt;
        // Jacobi diag of (M/dt + K)
        double diag = m.lumpM[i] * inv_dt;
        for (int k = m.k_ptr[i]; k < m.k_ptr[i + 1]; ++k)
            if (m.k_col[k] == i) diag += m.k_val[k];
        D[i] = 1.0 / diag;
    }
    spmv(m, x, Ap, inv_dt);
    double rz = 0.0, rhs2 = dot(rhs, rhs);
    for (int i = 0; i < n; ++i) {
        r[i] = rhs[i] - Ap[i];
        z[i] = D[i] * r[i];
        p[i] = z[i];
        rz += r[i] * z[i];
    }
    const double tol2 = 1e-18 * rhs2;     // rel tol 1e-9
    int it = 0;
    for (; it < 400; ++it) {
        if (rz <= 0.0 || (it > 0 && dot(r, r) <= tol2)) break;
        spmv(m, p, Ap, inv_dt);
        const double alpha = rz / dot(p, Ap);
        double rr = 0.0;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            rr   += r[i] * r[i];
        }
        double rz2 = 0.0;
        for (int i = 0; i < n; ++i) {
            z[i] = D[i] * r[i];
            rz2 += r[i] * z[i];
        }
        const double beta = rz2 / rz;
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz2;
        if (rr <= tol2) { ++it; break; }
    }
    T = std::move(x);
    return it;
}

} // namespace dsmc::surf
