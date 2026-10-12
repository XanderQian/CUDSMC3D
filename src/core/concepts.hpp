// core/concepts.hpp — interface contracts used across the solver.
#pragma once

#include <concepts>
#include "core/types.hpp"
#include "particle/particle.hpp"

namespace dsmc {

/// Result of one axis exchange: device pointers into the backend's own
/// receive buffers (valid until the next exchange call).
struct AxisResult {
    Particle* lo   = nullptr;
    Index     n_lo = 0;
    Particle* hi   = nullptr;
    Index     n_hi = 0;
};

/// Backend contract: exchange packed migrants along one Cartesian axis.
template <typename B>
concept AxisExchanger =
    requires(B& b, int axis, const Particle* p, Particle* q, Index n) {
        { b.exchange_axis(axis, p, n, p, n) } -> std::same_as<AxisResult>;
        b.sync();
        b.attach_recv(q, q, n);
    };

/// Collision model contract: a Model<ScatterLaw, InternalModel> pair.
template <typename M>
concept CollisionModel = requires {
    typename M::scatter;
    typename M::internal;
};

} // namespace dsmc
