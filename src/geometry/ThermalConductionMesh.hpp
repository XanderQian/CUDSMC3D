// surf/cond_mesh.hpp — body-fitted unstructured conduction mesh.
//
// A Gmsh tetrahedral mesh filling the solid interior, used to evolve the
// solid temperature field  rho_p cp_p dT/dt = div(kappa_p grad T)  under
// the DSMC surface energy deposition.  Mesh data is stored in BODY-LOCAL
// coordinates so it moves rigidly with the body (material frame).
//
//   - load_cond_gmsh() parses ASCII .msh v2.2 / v4.x files (tets = type 4,
//     boundary tris = type 2).  Node tags are remapped to 0..nnode-1.
//   - assemble_cond() builds the lumped mass vector M_i = rho_p cp_p V_i
//     and the symmetric stiffness matrix K in CSR form for P1 tets.
//   - A uniform voxel grid buckets boundary faces by AABB overlap
//     (fvox_off/fvox_list CSR) so the device hit path can locate the
//     face under a surface point without a DSMC-triangle mapping.
//   - cond_solve_step() advances T by one backward-Euler step with a
//     Jacobi-preconditioned CG:  (M/dt + K) T1 = (M/dt) T0 + Q/dt.
//
// Host-only: config.cpp parses `cond_mesh:` YAML, solver.hpp owns the
// per-body host mirror of the temperature field and drives the solve.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace dsmc::surf {

/// One body's internal conduction mesh (body-local coordinates).
/// dim=3: tets + boundary triangles;  dim=2: triangles + boundary edges
/// (a planar mesh of the body's cross-section, conduction per unit
/// depth scaled by `extrude` [m] so deposits stay in real joules).
struct ThermalConductionMesh {
    int                dim = 3;
    // ---- mesh -------------------------------------------------------
    std::vector<float> nodes;    ///< [3*nnode] vertex coords (z=0 in 2-D)
    std::vector<int>   tets;     ///< [dim+1]*nel volume/area connectivity
    std::vector<int>   bfaces;   ///< [dim]*nface boundary connectivity
    std::vector<int>   lines;    ///< type-1 elements (dim-2 boundary src)
    double             volume = 0.0;   ///< sum of tet volumes [m^3]
    double             extrude = 1.0;  ///< 2-D depth for energetics [m]

    // ---- material ---------------------------------------------------
    double kappa = 0.0;          ///< solid conductivity [W/(m K)]
    double rho_cp = 0.0;         ///< volumetric heat capacity rho*cp [J/(m^3 K)]

    // ---- P1 FEM (assembled once at load) ----------------------------
    std::vector<double> lumpM;   ///< [nnode] lumped mass rho_cp * V_i [J/K]
    std::vector<int>    k_ptr;   ///< [nnode+1] CSR row offsets of K
    std::vector<int>    k_col;   ///< CSR column indices (sorted per row)
    std::vector<double> k_val;   ///< CSR values kappa * int(grad N_i . grad N_j)

    // ---- boundary-face location grid --------------------------------
    /// Uniform grid over the mesh AABB (plus 1-voxel pad); every face is
    /// bucketed into ALL voxels its AABB overlaps so a surface point
    /// anywhere near the boundary finds its containing face by scanning
    /// only a small neighbourhood.
    int                fvox_n[3] = {0, 0, 0};
    float              fvox_lo[3] = {0.f, 0.f, 0.f};
    float              fvox_dx = 0.f;
    std::vector<int>   fvox_off;    ///< [nvox+1] CSR offsets
    std::vector<int>   fvox_list;   ///< face indices per voxel

    int nnode() const { return static_cast<int>(nodes.size() / 3); }
    int nelem() const { return static_cast<int>(tets.size() / (dim + 1)); }
    int nface() const { return static_cast<int>(bfaces.size() / dim); }
};

/// Parse an ASCII Gmsh .msh file (v2.2 or v4.x) keeping nodes, type-4
/// tets and type-2 boundary triangles.  Throws on unsupported content.
ThermalConductionMesh load_cond_gmsh(const std::string& path);

/// Assemble lumped mass + stiffness and build the face-location grid.
/// `kappa` [W/mK], `rho` [kg/m^3], `cp` [J/(kg K)] — constant isotropic.
/// `fvox_dx` sets the face-bucket grid spacing (0 -> auto ~ mesh size/16).
void assemble_cond(ThermalConductionMesh& m, double kappa, double rho, double cp,
                   double fvox_dx);

/// One backward-Euler conduction step on host:
///   (M/dt + K) T1 = (M/dt) T0 + q/dt
/// `q` [nnode] is the total energy deposited at each node over the step
/// window [J] (positive = into the solid).  `T` is updated in place.
/// Returns the CG iteration count.  Jacobi-preconditioned, rel-tol 1e-9.
int cond_solve_step(const ThermalConductionMesh& m, std::vector<double>& T,
                    const std::vector<double>& q, double dt);

} // namespace dsmc::surf
