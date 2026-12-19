// parallel/nccl_comm.hpp — RAII node-local NCCL communicator.
//
// The communicator covers ONLY the ranks of mpi.node_comm() (one GPU per
// rank).  The uniqueId is broadcast inside the node comm, so no global
// coordination is needed.  All NCCL ops are issued by the caller on the
// solver's stream — this class owns no stream.
#pragma once

#ifdef DSMC_WITH_NCCL

#include <nccl.h>
#include <cuda_runtime.h>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include "numerics/PrecisionTypes.hpp"
#include "mpi/MpiRuntime.hpp"

namespace dsmc {

class NcclError : public std::runtime_error {
public:
    explicit NcclError(const std::string& s) : std::runtime_error(s) {}
};

#define DSMC_NCCL_CHECK(expr)                                                    \
    do { ncclResult_t _r = (expr);                                               \
         if (_r != ncclSuccess)                                                  \
             throw ::dsmc::NcclError(std::string("NCCL: ") +                     \
                 ncclGetErrorString(_r) + " at " #expr); } while (0)

#define DSMC_CUDA_CHECK(expr)                                                    \
    do { cudaError_t _e = (expr);                                                \
         if (_e != cudaSuccess)                                                  \
             throw ::dsmc::NcclError(std::string("CUDA: ") +                     \
                 cudaGetErrorString(_e) + " at " #expr); } while (0)

/// NCCL communicator over the node-local ranks of `mpi`.
class NcclCommunicator {
public:
    explicit NcclCommunicator(const MpiRuntime& mpi) {
        ncclUniqueId id;
        if (mpi.local_rank() == 0) DSMC_NCCL_CHECK(ncclGetUniqueId(&id));
        DSMC_MPI_CHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0,
                                 mpi.node_comm()));
        DSMC_NCCL_CHECK(ncclCommInitRank(&comm_, mpi.local_size(), id,
                                         mpi.local_rank()));
    }
    NcclCommunicator(const NcclCommunicator&) = delete;
    NcclCommunicator& operator=(const NcclCommunicator&) = delete;
    ~NcclCommunicator() { ncclCommDestroy(comm_); }

    ncclComm_t comm() const { return comm_; }

    /// True when this node has more than one rank — otherwise NCCL would
    /// never be exercised.
    bool useful(const MpiRuntime& mpi) const { return mpi.local_size() > 1; }

private:
    ncclComm_t comm_ = nullptr;
};

} // namespace dsmc
#endif // DSMC_WITH_NCCL
