// mesh/octree_grid.hpp — GPU-native 2-D quadtree / 3-D octree adaptive mesh
// refinement (AMR) built on top of the local Cartesian root block `Grid`.
//
// Design highlights (zero pointer chasing, zero runtime cudaMalloc):
//   * Level-0 cells are the `g.n_cells` cells of the rank's uniform Cartesian
//     block `Grid`, so MPI domain decomposition and particle migration are
//     100% unchanged.
//   * `amr_nodes[]` is a flat array of 32-bit signed indices:
//       - nodes[0 .. n_root-1] correspond to Level-0 root cells.
//       - nodes[u] <  0 : leaf cell with `leaf_id = ~nodes[u]` in [0, n_leaves).
//       - nodes[u] >= 0 : internal node whose K = 4 (2-D) or 8 (3-D) children
//                         sit contiguously at `nodes[nodes[u] + oct]`.
//   * Particle -> leaf lookup (`locate_amr`) maps x to the root cell in O(1)
//     and shifts the fractional coordinates by 1 bit per refinement level —
//     no bounding-box tests, coalesced across warps for spatially sorted
//     particles.
//   * Effective cell volume is folded directly into `flow_frac[leaf_id]` as
//     `cut_frac * 2^(-D * level)`, so `k_collide`, `k_sample`, `k_th_state`
//     run on adaptive leaf cells with zero kernel changes.
#pragma once

#include <cstdint>
#include <cmath>
#include "numerics/PrecisionTypes.hpp"
#include "mesh/CartesianBlock.hpp"

namespace dsmc {

inline constexpr unsigned kMaxAmrBoxes = 8;
inline constexpr unsigned kMaxAmrLevel = 6;

/// One static refinement box in physical coordinates.
struct RefinementRegion {
    float lo[3]{};
    float hi[3]{};
    int   level = 0;
};

/// One active leaf cell of the quadtree (2-D) or octree (3-D).
struct OctreeLeaf {
    float         lo[3]{};            ///< physical lower corner [m]
    float         dx[3]{};            ///< physical cell dimensions [m]
    Index         root_cell   = 0;    ///< Level-0 root cell index in [0, g.n_cells)
    Index         node_idx    = 0;    ///< index of this leaf's slot in amr_nodes[]
    Index         parent_node = -1;   ///< parent slot in amr_nodes[] (-1 at level 0)
    std::uint8_t  level       = 0;    ///< refinement level 0 .. max_level
    std::uint8_t  child_slot  = 0;    ///< octant/quadrant 0..K-1 inside parent
    std::uint16_t pad         = 0;
};

/// POD parameter bundle passed by value to the GPU AMR adaptation kernels.
struct AdaptiveMeshParameters {
    int    max_level  = 0;     ///< cap on refinement depth (0 = uniform)
    int    surf_level = 0;     ///< target level for cells near immersed bodies
    float  surf_band  = 1.5f;  ///< surface distance band in units of cell dx
    float  kn_split   = 0.0f;  ///< refine when dx / lambda_mfp > kn_split (>0 enables)
    float  kn_merge   = 0.0f;  ///< coarsen when dx / lambda_mfp < kn_merge
    int    min_ppc    = 8;     ///< minimum particles/cell required after split
    int    is_2d      = 0;     ///< 1 = 2-D quadtree (K=4, z unsplit), 0 = 3-D octree (K=8)
    int    n_boxes    = 0;
    RefinementRegion boxes[kMaxAmrBoxes]{};

    DSMC_HD constexpr int n_children() const { return is_2d ? 4 : 8; }

    /// Volume scale factor V_leaf / V_root = 2^(-D * level).
    DSMC_HD constexpr float vol_scale(int lvl) const {
        const int shift = (is_2d ? 2 : 3) * lvl;
        return 1.0f / static_cast<float>(1u << shift);
    }
};

/// Map a physical position `x` to its owning leaf cell index in [0, n_leaves),
/// or -1 when outside the local block `g`.  When `amr_nodes == nullptr`, falls
/// back to the uniform Cartesian `g.locate(x)`.
DSMC_HD inline Index locate_amr(const CartesianBlock& g, const Index* amr_nodes,
                                bool is_2d, const math::Vector<VReal,3>& x) {
    Index c[3];
    Real  frac[3];
    for (std::size_t d = 0; d < 3; ++d) {
        const Real s = (static_cast<Real>(x[d]) - g.lo[d]) * g.inv_dx[d];
        const Real fl = floor(s);
        const Index i = static_cast<Index>(fl);
        if (i < 0 || i >= g.n_local[d]) return Index(-1);
        c[d]    = i;
        frac[d] = s - fl;
    }
    const Index root_id = c[0] + g.n_local[0] * (c[1] + g.n_local[1] * c[2]);
    if (!amr_nodes) return root_id;

    Index cur = amr_nodes[root_id];
    int guard = 0;
    while (cur >= 0 && guard++ < static_cast<int>(kMaxAmrLevel + 2)) {
        frac[0] *= 2.0;
        frac[1] *= 2.0;
        int oct = 0;
        if (frac[0] >= 1.0) { oct |= 1; frac[0] -= 1.0; }
        if (frac[1] >= 1.0) { oct |= 2; frac[1] -= 1.0; }
        if (!is_2d) {
            frac[2] *= 2.0;
            if (frac[2] >= 1.0) { oct |= 4; frac[2] -= 1.0; }
        }
        cur = amr_nodes[cur + oct];
    }
    return cur < 0 ? (~cur) : root_id;
}

} // namespace dsmc
