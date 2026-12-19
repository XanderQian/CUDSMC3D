// bc/boundary.hpp — boundary kinds and per-face parameters (3-D, 6 faces).
#pragma once

#include <array>
#include <cstdint>
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

enum class BoundaryKind : std::uint8_t {
    WallDiffuse,   ///< fully accommodating diffuse wall at T_wall
    WallSpecular,  ///< mirror reflection (also used as symmetry plane)
    WallMixed,     ///< specular fraction (1-alpha), diffuse alpha
    Inlet,         ///< Maxwellian efflux into domain; leaving particles escape
    Outlet,        ///< vacuum / supersonic exit: particles leave, none enter
    Periodic,      ///< wrap to opposite face of the *global* domain
    Internal,      ///< face shared with another MPI rank (no physics here)
};

/// Run-time numbers attached to each face (face id = 2*axis+side).
struct BoundaryParameters {
    std::array<Real,6>      T{};     ///< wall/inlet temperature [K]
    std::array<math::Vector<VReal,3>,6> vel{};///< inlet drift / wall velocity
    std::array<Real,6>      n_in{};  ///< inlet number density [1/m^3]
    std::array<Real,6>      alpha{}; ///< diffuse fraction for WallMixed
};

/// Boundary-condition numbers for one face, as parsed from YAML.
struct FaceBoundaryParameters {
    Real          T     = 300.0;
    math::Vector<VReal,3>  vel{};
    Real          n_in  = 0.0;
    Real          alpha = 1.0;
};

DSMC_HD constexpr bool is_wall(BoundaryKind k) {
    return k == BoundaryKind::WallDiffuse || k == BoundaryKind::WallSpecular ||
           k == BoundaryKind::WallMixed;
}

} // namespace dsmc
