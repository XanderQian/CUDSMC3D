// mesh/structured_grid.hpp — uniform Cartesian structured grid (3-D).
// One rank owns a contiguous rectilinear block of the global grid; physical
// cell size is identical everywhere so particle->cell mapping is a multiply.
// Indexing: x-fastest row-major, idx = x + nx*y + nx*ny*z.
#pragma once

#include <array>
#include <cmath>
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

/// Flattened cell index inside a rectilinear block, x-fastest row-major.
DSMC_HD constexpr Index linear_index(const std::array<Index,3>& c,
                                     const std::array<Index,3>& ext) {
    return c[0] + ext[0] * (c[1] + ext[1] * c[2]);
}

/// Local Cartesian block (view of the global grid).
struct CartesianBlock {
    math::Vector<Real,3>   lo{}, hi{};        ///< local physical bounds
    math::Vector<Real,3>   glo{}, ghi{};      ///< global domain bounds
    math::Vector<Real,3>   dx{}, inv_dx{};    ///< cell size (uniform)
    std::array<Index,3> n_local{};   ///< cells owned by this rank per axis
    std::array<Index,3> n_global{};  ///< cells of the whole domain per axis
    std::array<Index,3> i0{};        ///< global index of local cell (0,0,0)
    Index n_cells = 0;
    Real  cell_vol = 0;
    /// 1 when the local face coincides with a global boundary (physical BC),
    /// 0 when it abuts another rank (internal).
    std::array<std::uint8_t,6> phys_face{};
    /// 1 when the face is on a periodic global edge AND this rank is an edge
    /// block: packed positions get wrapped by the domain length.
    std::array<std::uint8_t,6> wrap_face{};

    /// Physical position -> local cell index, or -1 outside the block.
    /// NOTE: floor() before the Index cast — truncation toward zero
    /// mislocates negative/out-of-domain coordinates.
    DSMC_HD Index locate(const math::Vector<VReal,3>& x) const {
        Index c[3];
        for (std::size_t d = 0; d < 3; ++d) {
            const VReal s = (x[d] - static_cast<VReal>(lo[d]))
                          * static_cast<VReal>(inv_dx[d]);
            const Index i = static_cast<Index>(floor(static_cast<Real>(s)));
            if (i < 0 || i >= n_local[d]) return Index(-1);
            c[d] = i;
        }
        return c[0] + n_local[0] * (c[1] + n_local[1] * c[2]);
    }

    /// Cell coordinates of linear index c (inverse of locate).
    DSMC_HD void cell_coords(Index c, Index out[3]) const {
        out[0] = c % n_local[0];
        c /= n_local[0];
        out[1] = c % n_local[1];
        out[2] = c / n_local[1];
    }

    /// Face plane position & area.  f = 2*axis + side.
    DSMC_HD Real face_pos(std::size_t f) const {
        return (f & 1) ? hi[faceAxis(f)] : lo[faceAxis(f)];
    }
    DSMC_HD Real face_area(std::size_t f) const {
        const std::size_t a = faceAxis(f);
        Real A = 1.0;
        for (std::size_t d = 0; d < 3; ++d)
            if (d != a) A *= (hi[d] - lo[d]);
        return A;
    }
};

} // namespace dsmc
