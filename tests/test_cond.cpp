// tests/test_cond.cpp — conduction mesh: .msh parse, FEM assembly,
// backward-Euler solve, boundary-face lookup.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <vector>

#include "geometry/ThermalConductionMesh.hpp"

using Catch::Matchers::WithinAbs;
using dsmc::surf::ThermalConductionMesh;
using dsmc::surf::assemble_cond;
using dsmc::surf::cond_solve_step;
using dsmc::surf::load_cond_gmsh;

namespace {

/// Write a minimal Gmsh v2.2 file with one tet (nodes 1-4) + its four
/// boundary triangles.  Unit tet: (0,0,0) (1,0,0) (0,1,0) (0,0,1).
std::string write_unit_tet(const char* path) {
    std::ofstream f(path);
    f << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
         "$Nodes\n4\n"
         "1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n"
         "$EndNodes\n"
         "$Elements\n5\n"
         "1 2 0 2 1 3\n"    // bottom z=0: n1 n2 n3
         "2 2 0 1 2 4\n"    // y=0
         "3 2 0 1 4 3\n"    // x=0
         "4 2 0 2 3 4\n"    // slanted face
         "5 4 0 1 2 3 4\n"  // the tet
         "$EndElements\n";
    return path;
}

} // namespace

TEST_CASE("cond_mesh parses a v2.2 gmsh file", "[cond]") {
    const char* path = "/tmp/dsmc_cond_unit.msh";
    write_unit_tet(path);
    ThermalConductionMesh m = load_cond_gmsh(path);
    REQUIRE(m.nnode() == 4);
    REQUIRE(m.nelem() == 1);
    REQUIRE(m.nface() == 4);
    // node 2 should sit at x=1
    REQUIRE(m.nodes[3] == 1.0f);
}

TEST_CASE("cond_mesh assembly: lumped mass + stiffness", "[cond]") {
    const char* path = "/tmp/dsmc_cond_unit.msh";
    write_unit_tet(path);
    ThermalConductionMesh m = load_cond_gmsh(path);
    const double kap = 10.0, rho = 2000.0, cp = 500.0;
    assemble_cond(m, kap, rho, cp, 0.0);
    // unit tet volume = 1/6
    REQUIRE_THAT(m.volume, WithinAbs(1.0 / 6.0, 1e-12));
    // lumped mass: rho*cp*V/4 per node
    const double mv = rho * cp * (1.0 / 6.0) / 4.0;
    for (int i = 0; i < 4; ++i)
        REQUIRE_THAT(m.lumpM[i], WithinAbs(mv, 1e-9 * mv));
    // K symmetric, rows sum to zero (Neumann-consistent stiffness)
    REQUIRE(m.k_ptr.size() == 5);
    std::vector<double> sum(m.nnode(), 0.0), diag(m.nnode(), 0.0);
    for (int i = 0; i < m.nnode(); ++i)
        for (int k = m.k_ptr[i]; k < m.k_ptr[i + 1]; ++k) {
            sum[i] += m.k_val[k];
            if (m.k_col[k] == i) diag[i] = m.k_val[k];
        }
    for (int i = 0; i < m.nnode(); ++i) {
        REQUIRE_THAT(sum[i], WithinAbs(0.0, 1e-8));
        REQUIRE(diag[i] > 0.0);            // SPD: positive diagonals
    }
    // symmetry: for every (i,j) there is an equal (j,i)
    for (int i = 0; i < m.nnode(); ++i)
        for (int k = m.k_ptr[i]; k < m.k_ptr[i + 1]; ++k) {
            const int j = m.k_col[k];
            double back = 0.0;
            for (int q = m.k_ptr[j]; q < m.k_ptr[j + 1]; ++q)
                if (m.k_col[q] == i) back = m.k_val[q];
            REQUIRE_THAT(m.k_val[k], WithinAbs(back, 1e-12));
        }
    // face bucket grid covers the mesh
    REQUIRE(m.fvox_off.size() > 1);
    REQUIRE(m.fvox_list.size() == size_t(m.fvox_off.back()));
}

TEST_CASE("cond_mesh backward-Euler: energy conservation", "[cond]") {
    const char* path = "/tmp/dsmc_cond_unit.msh";
    write_unit_tet(path);
    ThermalConductionMesh m = load_cond_gmsh(path);
    assemble_cond(m, 10.0, 2000.0, 500.0, 0.0);
    const int n = m.nnode();
    std::vector<double> T(n, 300.0), q(n, 0.0);
    // deposit Q Joules at node 0 for dt = 1 s
    const double Q = 1e3;
    q[0] = Q;
    cond_solve_step(m, T, q, 1.0);
    // lumped thermal energy gain must equal the deposit
    double e0 = 0.0, e1 = 0.0;
    for (int i = 0; i < n; ++i) {
        e1 += m.lumpM[i] * T[i];
        e0 += m.lumpM[i] * 300.0;
    }
    REQUIRE_THAT(e1 - e0, WithinAbs(Q, 1e-6 * Q));
    // and the field must have diffused: T[0] > T[3] (opposite corner)
    REQUIRE(T[0] > T[3]);
    REQUIRE(T[0] > 300.0);
}

TEST_CASE("cond_mesh solves a v4 file too", "[cond]") {
    const char* path = "/tmp/dsmc_cond_unit_v4.msh";
    {
        std::ofstream f(path);
        // Gmsh 4.1 ASCII: 1 node block + 1 tri block + 1 tet block
        f << "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
             "$Entities\n"
             "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n" // dummy:
             "$EndEntities\n"
             "$Nodes\n"
             "1 4 1 4\n"   // 1 entity block, 4 nodes, tags 1..4
             "3 1 0 4\n"   // entityDim=3 entityTag=1 parametric=0 4 nodes
             "1\n2\n3\n4\n"
             "0 0 0\n1 0 0\n0 1 0\n0 0 1\n"
             "$EndNodes\n"
             "$Elements\n"
             "2 5 1 5\n"   // 2 blocks, 5 elements
             "2 7 2 4\n"   // dim2 entity7 type2 (tri) 4 elements
             "1 1 2 3\n2 1 2 4\n3 1 4 3\n4 2 3 4\n"
             "3 1 4 1\n"   // dim3 entity1 type4 (tet) 1 element
             "5 1 2 3 4\n"
             "$EndElements\n";
    }
    ThermalConductionMesh m = load_cond_gmsh(path);
    REQUIRE(m.nnode() == 4);
    REQUIRE(m.nelem() == 1);
    REQUIRE(m.nface() == 4);
}

TEST_CASE("cond_mesh 2-D: unit-square tris + boundary edges", "[cond]") {
    const char* path = "/tmp/dsmc_cond_sq2d.msh";
    {
        std::ofstream f(path);
        // unit square split along the diagonal: 2 tris + 4 boundary
        // edges (v2.2, type 2 tris, type 1 lines)
        f << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
             "$Nodes\n4\n"
             "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n"
             "$EndNodes\n"
             "$Elements\n6\n"
             "1 1 0 1 2\n"      // bottom edge
             "2 1 0 2 3\n"      // right
             "3 1 0 3 4\n"      // top
             "4 1 0 4 1\n"      // left
             "5 2 0 1 2 4\n"    // tri 1
             "6 2 0 2 3 4\n"    // tri 2
             "$EndElements\n";
    }
    ThermalConductionMesh m = load_cond_gmsh(path);
    REQUIRE(m.dim == 2);
    REQUIRE(m.nnode() == 4);
    REQUIRE(m.nelem() == 2);
    REQUIRE(m.nface() == 4);
    m.extrude = 0.5;
    const double kap = 4.0, rho = 1000.0, cp = 800.0;
    assemble_cond(m, kap, rho, cp, 0.0);
    // volume = area * extrude = 1 * 0.5
    REQUIRE_THAT(m.volume, WithinAbs(0.5, 1e-12));
    // lumped mass shares: corner nodes each see A/3*extrude total
    // node 1 touches 1 tri, node 2 touches 2, etc.
    double Mtot = 0.0;
    for (int i = 0; i < 4; ++i) Mtot += m.lumpM[i];
    REQUIRE_THAT(Mtot, WithinAbs(rho * cp * 0.5, 1e-9));
    // energy conservation through one backward-Euler step
    std::vector<double> T(4, 300.0), q(4, 0.0);
    q[0] = 50.0;
    cond_solve_step(m, T, q, 0.5);
    double e1 = 0.0;
    for (int i = 0; i < 4; ++i) e1 += m.lumpM[i] * T[i];
    REQUIRE_THAT(e1, WithinAbs(rho * cp * 0.5 * 300.0 + 50.0, 1e-3));
}
