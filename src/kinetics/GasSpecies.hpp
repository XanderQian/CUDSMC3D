// gas/species.hpp — species kinetic parameters, preset table, GasTable.
//
// Multi-species design: SpeciesParams is a POD carried to device inside
// GasTable (a fixed-capacity array passed by value to kernels — ~1 KiB,
// well under the 4 KiB kernel-parameter limit).  Compile-time presets for
// common species live in `preset::`; YAML may override any numeric field.
#pragma once

#include <array>
#include <cstdint>
#include <cmath>
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

/// Kinetic parameters for one species (VHS/VSS family + Larsen-Borgnakke).
struct SpeciesParameters {
    Real   mass      = 4.650e-26;   ///< molecular mass [kg]
    Real   d_ref     = 4.17e-10;    ///< reference diameter [m]
    Real   t_ref     = 273.0;       ///< reference temperature [K]
    Real   omega     = 0.74;        ///< viscosity temperature exponent
    Real   alpha     = 1.0;         ///< VSS scattering parameter (1.0 = VHS)
    Real   zeta_rot  = 2.0;         ///< rotational dof (0 = monatomic)
    Real   z_rot     = 5.0;         ///< rotational collision number Z_rot
    Real   zeta_vib  = 0.0;         ///< vibrational dof (0 = frozen)
    Real   z_vib     = 10.0;        ///< vibrational collision number Z_vib
    Real   t_vib     = 3390.0;      ///< characteristic vibrational temp [K]

    DSMC_HD constexpr Real referenceCrossSection() const {
        return Real(3.14159265358979323846) * d_ref * d_ref;
    }
};

/// Fixed-capacity table of species, passed BY VALUE to kernels.
/// `frac[s]` = number fraction used for init/emission draws (normalised).
template <unsigned MaxSp>
struct GasSpeciesTable {
    std::array<SpeciesParameters, MaxSp> sp{};
    std::array<Real, MaxSp>          cdf{};    ///< cumulative fraction
    std::array<const char*, MaxSp>   names{};  ///< host-side only
    std::uint8_t n = 1;
    /// Fraction-weighted mixture means, filled at load time (host computes,
    /// kernels just read): used for bulk T/T_rot/T_vib diagnostics.
    Real mass_avg     = 0.0;
    Real zeta_rot_avg = 0.0;
    Real zeta_vib_avg = 0.0;

    /// Draw a species index from a uniform deviate u ∈ [0,1).
    DSMC_HD std::uint8_t draw(float u) const {
        for (std::uint8_t s = 0; s < n; ++s)
            if (u < static_cast<float>(cdf[s])) return s;
        return static_cast<std::uint8_t>(n - 1);
    }
};

inline constexpr unsigned maxSpeciesCount = 8;
using GasMixture = GasSpeciesTable<maxSpeciesCount>;

/// Collision parameters for an unlike pair (Bird-style arithmetic mixing of
/// VSS reference quantities; mass is stored as 2*m_r so callers keep the
/// "0.5*mass" reduced-mass convention from the single-species code).
DSMC_HD inline SpeciesParameters pairParameters(const SpeciesParameters& a,
                                         const SpeciesParameters& b) {
    SpeciesParameters p;
    p.mass  = Real(2.0) * a.mass * b.mass / (a.mass + b.mass);
    p.d_ref = Real(0.5) * (a.d_ref + b.d_ref);
    p.t_ref = std::sqrt(a.t_ref * b.t_ref);
    p.omega = Real(0.5) * (a.omega + b.omega);
    p.alpha = Real(0.5) * (a.alpha + b.alpha);
    return p;
}

// ---------------------------------------------------------------------------
// Compile-time presets (host side).  Values: Bird, "Molecular Gas Dynamics
// of Small Molecules"/GAS tables — overridable via YAML.
// ---------------------------------------------------------------------------
namespace preset {

inline constexpr SpeciesParameters N2{
    .mass = 4.650e-26, .d_ref = 4.17e-10, .t_ref = 273.0, .omega = 0.74,
    .alpha = 1.0, .zeta_rot = 2.0, .z_rot = 5.0,
    .zeta_vib = 2.0, .z_vib = 10.0, .t_vib = 3390.0};

inline constexpr SpeciesParameters O2{
    .mass = 5.313e-26, .d_ref = 4.07e-10, .t_ref = 273.0, .omega = 0.77,
    .alpha = 1.0, .zeta_rot = 2.0, .z_rot = 5.0,
    .zeta_vib = 2.0, .z_vib = 10.0, .t_vib = 2270.0};

inline constexpr SpeciesParameters Ar{
    .mass = 6.633e-26, .d_ref = 4.17e-10, .t_ref = 273.0, .omega = 0.81,
    .alpha = 1.0, .zeta_rot = 0.0, .z_rot = 5.0,
    .zeta_vib = 0.0, .z_vib = 10.0, .t_vib = 0.0};

inline constexpr SpeciesParameters Xe{
    .mass = 2.180e-25, .d_ref = 5.74e-10, .t_ref = 273.0, .omega = 0.85,
    .alpha = 1.0, .zeta_rot = 0.0, .z_rot = 5.0,
    .zeta_vib = 0.0, .z_vib = 10.0, .t_vib = 0.0};

inline constexpr SpeciesParameters He{
    .mass = 6.646e-27, .d_ref = 2.33e-10, .t_ref = 273.0, .omega = 0.66,
    .alpha = 1.0, .zeta_rot = 0.0, .z_rot = 5.0,
    .zeta_vib = 0.0, .z_vib = 10.0, .t_vib = 0.0};

} // namespace preset

inline constexpr Real kBoltzmann = 1.380649e-23;

} // namespace dsmc
