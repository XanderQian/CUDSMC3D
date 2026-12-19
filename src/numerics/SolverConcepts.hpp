// numerics/SolverConcepts.hpp — compile-time interface contracts for MPI
// exchange backends and binary collision physics policies.
#pragma once

#include "numerics/PrecisionTypes.hpp"
#include "particles/SimulationParticle.hpp"
#include <concepts>

namespace dsmc {

/// Device pointers to received migrants after a single Cartesian-axis exchange.
struct AxisExchangeResult {
    SimulationParticle* low = nullptr;
    Index lowCount = 0;
    SimulationParticle* high = nullptr;
    Index highCount = 0;
};

/// Contract for a Cartesian-axis particle migration backend (NCCL / CUDA-MPI / staged).
template <typename ExchangeBackend>
concept AxisExchangeBackend =
    requires(ExchangeBackend& backend, int axis, const SimulationParticle* sendPtr,
             SimulationParticle* recvPtr, Index count) {
        { backend.exchangeAxis(axis, sendPtr, count, sendPtr, count) }
            -> std::same_as<AxisExchangeResult>;
        backend.sync();
        backend.attachRecv(recvPtr, recvPtr, count);
    };

/// Contract for a composed collision model: ScatteringLaw x InternalEnergyExchange.
template <typename Physics>
concept CollisionPhysicsConcept = requires {
    typename Physics::Scattering;
    typename Physics::Internal;
};

} // namespace dsmc
