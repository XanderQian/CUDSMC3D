// particle/particle.hpp — particle record, flags, per-cell accumulators.
//
// AoS layout: one POD record per simulated molecule — the migration wire
// format must stay fixed across ranks and backends.  Sorting never moves
// these records; it permutes indices (see device/sort).
#pragma once

#include <cstdint>
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

/// Particle flag bits.
enum class ParticleFlag : std::uint8_t {
    Alive   = 0,
    Dead    = 0x01,    ///< left domain / hit an outflow face
    SentLo0 = 0x02,    ///< per-(axis,side) "already migrated" marks
};

DSMC_HD constexpr std::uint8_t deadFlag() { return 0x01; }
DSMC_HD constexpr std::uint8_t sentFlag(int axis, int side) {
    return static_cast<std::uint8_t>(1u << (1 + 2 * axis + side));
}

/// One simulated particle (= F_N real molecules).
struct SimulationParticle {
    math::Vector<VReal,3> x;         ///< position [m]
    math::Vector<VReal,3> v;         ///< velocity [m/s]
    VReal        e_rot;     ///< rotational energy [J]
    VReal        e_vib;     ///< vibrational energy [J]
    std::uint8_t species;   ///< index into SpeciesTable
    std::uint8_t flag;      ///< PFlag bits
};

/// Per-cell sampling accumulators (atomicAdd targets on device).
struct CellSamplingAccumulator {
    Real  n;         ///< sum of particle counts
    Real  vsum[3];   ///< sum of velocities
    Real  v2sum;     ///< sum of |v|^2
    Real  esum_rot;  ///< sum of rotational energy
    Real  esum_vib;  ///< sum of vibrational energy
    Real  sigcrmax;  ///< running max of sigma_T*c_r for NTC
    Index ncoll;     ///< accepted collisions (diagnostic)
};

/// Number of macroscopic fields emitted by Ops::macro per cell:
/// {n, T_tr, ux, uy, uz, T_rot, T_vib, ncoll}.
inline constexpr int macroscopicFieldCount = 8;

} // namespace dsmc
