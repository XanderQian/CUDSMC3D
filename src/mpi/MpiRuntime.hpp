// parallel/mpi_env.hpp — RAII MPI environment + Cartesian topology +
// persistent node-local communicator.
//
// The node comm (MPI_Comm_split_type SHARED) is kept alive: RouteTable uses
// it to decide which neighbours are reachable via NCCL, and the NCCL
// communicator itself is initialised over node-local ranks only.
#pragma once

#include <mpi.h>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

class MpiError : public std::runtime_error {
public:
    explicit MpiError(const std::string& s) : std::runtime_error(s) {}
};

#define DSMC_MPI_CHECK(expr)                                                     \
    do { int _e = (expr);                                                        \
         if (_e != MPI_SUCCESS)                                                  \
             throw ::dsmc::MpiError("MPI call failed: " #expr); } while (0)

class MpiRuntime {
public:
    MpiRuntime(int& argc, char**& argv) {
        int provided = 0;
        DSMC_MPI_CHECK(MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED,
                                       &provided));
        DSMC_MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank_));
        DSMC_MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size_));
        DSMC_MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD,
                                           MPI_COMM_TYPE_SHARED, rank_,
                                           MPI_INFO_NULL, &node_));
        DSMC_MPI_CHECK(MPI_Comm_rank(node_, &local_rank_));
        DSMC_MPI_CHECK(MPI_Comm_size(node_, &local_size_));
    }
    MpiRuntime(const MpiRuntime&) = delete;
    MpiRuntime& operator=(const MpiRuntime&) = delete;
    ~MpiRuntime() { MPI_Comm_free(&node_); MPI_Finalize(); }

    int      rank()       const { return rank_; }
    int      size()       const { return size_; }
    int      local_rank() const { return local_rank_; }
    int      local_size() const { return local_size_; }
    MPI_Comm node_comm()  const { return node_; }
    bool     is_root()    const { return rank_ == 0; }

    /// True when global rank `r` lives on this node (NCCL-reachable).
    bool on_node(int r) const {
        MPI_Group wg, ng;
        MPI_Comm_group(MPI_COMM_WORLD, &wg);
        MPI_Comm_group(node_, &ng);
        int lr = MPI_UNDEFINED;
        MPI_Group_translate_ranks(wg, 1, &r, ng, &lr);
        MPI_Group_free(&wg); MPI_Group_free(&ng);
        return lr != MPI_UNDEFINED;
    }

    /// Node-local rank of a global rank (MPI_UNDEFINED if off-node).
    int node_rank_of(int r) const {
        MPI_Group wg, ng;
        MPI_Comm_group(MPI_COMM_WORLD, &wg);
        MPI_Comm_group(node_, &ng);
        int lr = MPI_UNDEFINED;
        MPI_Group_translate_ranks(wg, 1, &r, ng, &lr);
        MPI_Group_free(&wg); MPI_Group_free(&ng);
        return lr;
    }

    /// Build the 3-D Cartesian communicator.  periodic[d]=1 iff both faces
    /// of axis d are Periodic.
    MPI_Comm cart_comm(const std::array<int,3>& periodic,
                       std::array<int,3>& dims_out,
                       std::array<int,3>& coords_out, bool axial = false) {
        std::array<int,3> dims{};
        if (axial) dims = {size_, 1, 1};
        else DSMC_MPI_CHECK(MPI_Dims_create(size_, 3, dims.data()));
        MPI_Comm cart;
        DSMC_MPI_CHECK(MPI_Cart_create(MPI_COMM_WORLD, 3, dims.data(),
                                       periodic.data(), /*reorder=*/axial ? 0 : 1,
                                       &cart));
        DSMC_MPI_CHECK(MPI_Cart_coords(cart, rank_, 3, coords_out.data()));
        dims_out = dims;
        return cart;
    }

    /// Neighbour ranks for faces 2*d (lo) and 2*d+1 (hi);
    /// MPI_PROC_NULL at physical boundaries.
    void cart_neighbors(MPI_Comm cart, int d, int& lo, int& hi) const {
        DSMC_MPI_CHECK(MPI_Cart_shift(cart, d, 1, &lo, &hi));
    }

    Count allreduce_sum(Count v) const {
        Count r;
        DSMC_MPI_CHECK(MPI_Allreduce(&v, &r, 1, MPI_INT64_T, MPI_SUM,
                                     MPI_COMM_WORLD));
        return r;
    }

private:
    int rank_ = 0, size_ = 1, local_rank_ = 0, local_size_ = 1;
    MPI_Comm node_ = MPI_COMM_NULL;
};

} // namespace dsmc
