// parallel/route_table.hpp — per-(axis,side) backend selection.
//
// For every Cartesian neighbour the route is decided once at start-up:
//   on-node neighbour + NCCL built     -> Backend::Nccl (nccl p2p peer)
//   off-node + CUDA-aware MPI          -> Backend::MpiCuda (device Sendrecv)
//   off-node, no CUDA awareness        -> Backend::MpiStaged (host staging)
//   MPI_PROC_NULL / self               -> Backend::None (solver skips it)
//
// `allow_nccl` (config "exchange: mpi") forces all routes to MPI.
#pragma once

#include <mpi.h>
#if defined(__has_include)
#  if __has_include(<mpi-ext.h>)
#    include <mpi-ext.h>
#  endif
#endif
#include <array>
#include "numerics/PrecisionTypes.hpp"
#include "mpi/MpiRuntime.hpp"

namespace dsmc {

enum class ExchangeBackend : std::uint8_t { None, Nccl, MpiCuda, MpiStaged };

/// One direction of one axis.
struct ExchangeRoute {
    int      rank      = MPI_PROC_NULL;  ///< global rank of the neighbour
    int      nccl_peer = -1;             ///< node-local rank when Nccl
    ExchangeBackend  backend   = ExchangeBackend::None;
};

/// routes[a][s] — neighbour reached by leaving through face 2*a+s.
using RouteTable = std::array<std::array<ExchangeRoute,2>,3>;

/// Runtime probe: may device buffers be handed to MPI calls directly?
/// OpenMPI exposes MPIX_Query_cuda_support() via mpi-ext.h (gated by the
/// opal_cuda_support MCA param); other MPI flavours get a conservative no.
inline bool mpi_cuda_aware() {
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    return MPIX_Query_cuda_support() != 0;
#else
    return false;
#endif
}

/// Build the route table from the Cartesian neighbour list.
/// cuda_aware: whether device buffers may be handed to MPI directly.
inline RouteTable build_routes(const MpiRuntime& mpi,
                               const std::array<std::array<int,2>,3>& nb,
                               bool allow_nccl, bool cuda_aware) {
    RouteTable rt{};
    for (int a = 0; a < 3; ++a) {
        for (int s = 0; s < 2; ++s) {
            ExchangeRoute r;
            r.rank = nb[a][s];
            if (r.rank == MPI_PROC_NULL || r.rank == mpi.rank()) {
                rt[a][s] = r;      // None (self handled by solver)
                continue;
            }
            const int lr = mpi.node_rank_of(r.rank);
            if (allow_nccl && lr != MPI_UNDEFINED) {
                r.backend   = ExchangeBackend::Nccl;
                r.nccl_peer = lr;
            } else {
                r.backend = cuda_aware ? ExchangeBackend::MpiCuda
                                       : ExchangeBackend::MpiStaged;
            }
            rt[a][s] = r;
        }
    }
    return rt;
}

} // namespace dsmc
