// main.cpp — entry point: MPI init, GPU binding, route table, dispatch.
//
//   mpirun -n <ranks> ./dsmc config.yaml [--exchange auto|nccl|mpi]
//
// Dispatch: CollisionModel ∈ {VhsLb, VssLb} is folded at compile time;
// the exchanger is always HybridExchange — its RouteTable picks
// Nccl/MpiCuda/MpiStaged per neighbour at start-up.
#include <cuda_runtime.h>
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include <string>

#include "numerics/PrecisionTypes.hpp"
#include "kinetics/GasSpecies.hpp"
#include "kinetics/BinaryCollisions.hpp"
#include "io/SimulationConfig.hpp"
#include "mpi/MpiRuntime.hpp"
#include "mpi/DecompositionTopology.hpp"
#include "mpi/ParticleExchange.hpp"
#ifdef DSMC_WITH_NCCL
#  include "mpi/NcclCommunicator.hpp"
#endif
#include "DsmcSimulation.hpp"

using namespace dsmc;

namespace {

int pick_device(int local_rank) {
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (ndev == 0) throw std::runtime_error("no CUDA devices visible");
    return local_rank % ndev;
}

template <class Coll, AxisExchangeBackend Ex>
int launch(const SimulationConfig& cfg, MpiRuntime& mpi, MPI_Comm cart,
           const std::array<int,3>& dims,
           const std::array<int,3>& coords,
           Ex& ex, cudaStream_t s) {
    DsmcSimulation<Coll, Ex> solver(cfg, mpi, cart, dims, coords, ex, s);
    solver.run();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        MpiRuntime mpi(argc, argv);
        if (argc < 2) {
            if (mpi.is_root())
                std::fprintf(stderr,
                    "usage: %s config.yaml [--exchange auto|nccl|mpi]\n",
                    argv[0]);
            return 1;
        }

        auto cres = SimulationConfig::load(argv[1]);
        if (!cres) {
            if (mpi.is_root())
                std::fprintf(stderr, "config error: %s\n",
                             cres.error().c_str());
            return 2;
        }
        const SimulationConfig cfg = *cres;

        // CLI override for the exchange backend
        std::string exch_name = cfg.exchange;
        for (int i = 2; i + 1 < argc; ++i)
            if (!std::strcmp(argv[i], "--exchange")) exch_name = argv[i + 1];

        const int dev = pick_device(mpi.local_rank());
        cudaSetDevice(dev);
        if (mpi.is_root())
            std::fprintf(stderr,
                "[dsmc] %d ranks (%d node-local), device %d on rank 0\n",
                mpi.size(), mpi.local_size(), dev);

        // Cartesian topology; an axis is periodic iff both its faces are.
        std::array<int,3> per{0,0,0};
        for (int d = 0; d < 3; ++d)
            per[d] = (cfg.bc_kind[2*d] == BoundaryKind::Periodic &&
                      cfg.bc_kind[2*d+1] == BoundaryKind::Periodic) ? 1 : 0;
        std::array<int,3> dims{}, coords{};
        if (cfg.axisymmetric && mpi.size() > cfg.cells[0])
            throw std::runtime_error("axisymmetric requires at least one axial cell per rank");
        MPI_Comm cart = mpi.cart_comm(per, dims, coords, cfg.axisymmetric);

        std::array<std::array<int,2>,3> nb{};
        for (int d = 0; d < 3; ++d)
            mpi.cart_neighbors(cart, d, nb[d][0], nb[d][1]);

        cudaStream_t stream;
        cudaStreamCreate(&stream);

#ifdef DSMC_WITH_NCCL
        const bool want_nccl = exch_name != "mpi";
        NcclCommunicator* nccl_ptr = nullptr;
        std::unique_ptr<NcclCommunicator> nccl;
        if (want_nccl && mpi.local_size() > 1) {
            nccl = std::make_unique<NcclCommunicator>(mpi);
            nccl_ptr = nccl.get();
        }
        if (exch_name == "nccl" && mpi.local_size() <= 1 && mpi.is_root())
            std::fprintf(stderr,
                "[dsmc] 'exchange: nccl' requested but every neighbour is "
                "off-node; using MPI routes anyway\n");
#else
        if ((exch_name == "nccl" || exch_name == "auto") && mpi.is_root())
            std::fprintf(stderr,
                "[dsmc] built without NCCL; MPI exchange only\n");
#endif

        const bool allow_nccl = exch_name != "mpi";
        const RouteTable rt = build_routes(mpi, nb, allow_nccl,
                                           mpi_cuda_aware());
#ifdef DSMC_WITH_NCCL
        ParticleExchange ex(cart, rt, stream, nccl_ptr);
#else
        ParticleExchange ex(cart, rt, stream);
#endif
        const int rc = (cfg.collision_model == "vhs")
            ? launch<collision::VhsLb>(cfg, mpi, cart, dims, coords, ex, stream)
            : launch<collision::VssLb>(cfg, mpi, cart, dims, coords, ex, stream);
        cudaStreamDestroy(stream);
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        int ini = 0, fin = 1;
        MPI_Initialized(&ini);
        MPI_Finalized(&fin);
        if (ini && !fin) MPI_Abort(MPI_COMM_WORLD, 3);
        return 3;
    }
}
