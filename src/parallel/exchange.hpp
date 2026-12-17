// parallel/exchange.hpp — hybrid particle-migration exchanger.
//
// Per axis the two neighbours are independent routes (see RouteTable):
//   Nccl      — grouped ncclSend/ncclRecv on the solver stream (intra-node)
//   MpiCuda   — MPI_Sendrecv directly on device pointers (CUDA-aware MPI)
//   MpiStaged — MPI_Sendrecv via host staging buffers (portable fallback)
//
// The tiny per-direction counts always ride MPI_Sendrecv on the host —
// they are already known there and this avoids a device round-trip.
//
// MPI payload uses the proven two-channel tag scheme:
//   tag 30+axis : send s_hi -> rh / recv r_lo <- rl
//   tag 40+axis : send s_lo -> rl / recv r_hi <- rh
// Distinct tags per direction make the same-peer case (a 2-rank periodic
// strip where rl == rh) pair up correctly; routes that are NCCL simply
// degrade their end of the Sendrecv to MPI_PROC_NULL.
//
// Deadlock safety: NCCL ops are stream-ordered (non-blocking) so posting
// the group before blocking MPI can never deadlock.  When both axis
// neighbours are the same NCCL peer, its first send (its lo-outflow) lands
// in our first posted recv slot — i.e. our HI inflow: slots are swapped.
#pragma once

#include <cuda_runtime.h>
#include <mpi.h>
#include <algorithm>
#include <array>
#include <vector>
#include "core/types.hpp"
#include "core/concepts.hpp"
#include "particle/particle.hpp"
#include "parallel/mpi_env.hpp"
#include "parallel/route_table.hpp"
#ifdef DSMC_WITH_NCCL
#  include "parallel/nccl_comm.hpp"
#else
namespace dsmc { class NodeNccl; }   // fwd: pointer param stays valid w/o NCCL
#endif

namespace dsmc {

class HybridExchange {
public:
    /// nccl may be null (built without NCCL, single-rank node, or forced
    /// off via config "exchange: mpi").  `stream` is the solver's — NCCL
    /// ops are queued on it, strictly ordered after the pack kernels.
    HybridExchange(MPI_Comm cart, const RouteTable& rt,
                   cudaStream_t stream, NodeNccl* nccl = nullptr)
        : cart_(cart), rt_(rt), s_(stream), nccl_(nccl) {}

    // A cluster run sends one contiguous wire record per migrant. Keep
    // counts in particles for all backends, even on a staged MPI route.
    void attach_recv(Particle* lo, Particle* hi, Index cap,
                     std::size_t record_bytes = sizeof(Particle)) {
        record_bytes_ = record_bytes;
        rlo_ = lo; rhi_ = hi; cap_ = cap;
    }

    /// Exchange migrants along one axis.
    /// slo/shi: device send payloads for the lo/hi neighbours.
    /// Returned device pointers are valid until the next call.
    AxisResult exchange_axis(int axis, const Particle* slo, Index nlo,
                             const Particle* shi, Index nhi) {
        const Route& rl = rt_[axis][0];
        const Route& rh = rt_[axis][1];

        // ---- counts on the host (directed rings, deadlock-free) -------
        Index rin[2] = {0, 0};
        MPI_Sendrecv(&nhi, 1, MPI_INT32_T, rh.rank, 10 + axis,
                     &rin[0], 1, MPI_INT32_T, rl.rank, 10 + axis,
                     cart_, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&nlo, 1, MPI_INT32_T, rl.rank, 20 + axis,
                     &rin[1], 1, MPI_INT32_T, rh.rank, 20 + axis,
                     cart_, MPI_STATUS_IGNORE);

        AxisResult r;
        r.n_lo = rin[0];                 // entering through my lo face
        r.n_hi = rin[1];
        r.lo = rlo_; r.hi = rhi_;

#ifdef DSMC_WITH_NCCL
        // ---- NCCL payload: one group for all nccl routes --------------
        const bool has_nccl = nccl_ &&
            (rl.backend == Backend::Nccl || rh.backend == Backend::Nccl);
        if (has_nccl) {
            ncclComm_t c = nccl_->comm();
            const auto PB = record_bytes_;
            // same peer on both sides -> swap slots (see header comment)
            const bool same = rl.backend == Backend::Nccl &&
                              rh.backend == Backend::Nccl &&
                              rl.nccl_peer == rh.nccl_peer;
            DSMC_NCCL_CHECK(ncclGroupStart());
            if (rl.backend == Backend::Nccl) {
                if (nlo) DSMC_NCCL_CHECK(ncclSend(slo, nlo * PB, ncclChar,
                                                  rl.nccl_peer, c, s_));
                const Index in = same ? r.n_hi : r.n_lo;
                Particle* buf  = same ? r.hi  : r.lo;
                if (in) DSMC_NCCL_CHECK(ncclRecv(buf, in * PB, ncclChar,
                                                 rl.nccl_peer, c, s_));
            }
            if (rh.backend == Backend::Nccl) {
                if (nhi) DSMC_NCCL_CHECK(ncclSend(shi, nhi * PB, ncclChar,
                                                  rh.nccl_peer, c, s_));
                const Index in = same ? r.n_lo : r.n_hi;
                Particle* buf  = same ? r.lo  : r.hi;
                if (in) DSMC_NCCL_CHECK(ncclRecv(buf, in * PB, ncclChar,
                                                 rh.nccl_peer, c, s_));
            }
            DSMC_NCCL_CHECK(ncclGroupEnd());
        }
#endif
        // ---- MPI payload: two-channel sendrecv ------------------------
        const int d_hi = is_mpi(rh) ? rh.rank : MPI_PROC_NULL;
        const int s_lo = is_mpi(rl) ? rl.rank : MPI_PROC_NULL;
        const int d_lo = is_mpi(rl) ? rl.rank : MPI_PROC_NULL;
        const int s_hi = is_mpi(rh) ? rh.rank : MPI_PROC_NULL;
        if (d_hi != MPI_PROC_NULL || s_lo != MPI_PROC_NULL ||
            d_lo != MPI_PROC_NULL || s_hi != MPI_PROC_NULL) {
            const bool staged = rl.backend == Backend::MpiStaged ||
                                rh.backend == Backend::MpiStaged;
            cudaStreamSynchronize(s_);   // pack kernels must be complete
            if (staged) exchange_mpi_staged(axis, slo, nlo, shi, nhi, r,
                                            d_lo, s_hi, d_hi, s_lo);
            else        exchange_mpi_device(axis, slo, nlo, shi, nhi, r,
                                            d_lo, s_hi, d_hi, s_lo);
        }
        return r;
    }

    /// Wait until queued device work (incl. NCCL payload) is complete.
    void sync() { cudaStreamSynchronize(s_); }

private:
    static bool is_mpi(const Route& r) {
        return r.backend == Backend::MpiCuda || r.backend == Backend::MpiStaged;
    }

    /// Device-direct MPI payload (CUDA-aware MPI).
    void exchange_mpi_device(int axis, const Particle* slo, Index nlo,
                             const Particle* shi, Index nhi, AxisResult& r,
                             int d_lo, int s_hi, int d_hi, int s_lo) {
        const auto PB = static_cast<int>(record_bytes_);
        MPI_Sendrecv(shi, nhi * PB, MPI_BYTE, d_hi, 30 + axis,
                     r.lo, r.n_lo * PB, MPI_BYTE, s_lo, 30 + axis,
                     cart_, MPI_STATUS_IGNORE);
        MPI_Sendrecv(slo, nlo * PB, MPI_BYTE, d_lo, 40 + axis,
                     r.hi, r.n_hi * PB, MPI_BYTE, s_hi, 40 + axis,
                     cart_, MPI_STATUS_IGNORE);
    }

    /// Host-staged MPI payload (portable fallback — also used when any
    /// route of this axis lacks CUDA awareness).
    void exchange_mpi_staged(int axis, const Particle* slo, Index nlo,
                             const Particle* shi, Index nhi, AxisResult& r,
                             int d_lo, int s_hi, int d_hi, int s_lo) {
        stage_slo_.resize(nlo * record_bytes_); stage_shi_.resize(nhi * record_bytes_);
        stage_rlo_.resize(r.n_lo * record_bytes_); stage_rhi_.resize(r.n_hi * record_bytes_);
        if (nlo) cudaMemcpy(stage_slo_.data(), slo, nlo * record_bytes_,
                            cudaMemcpyDeviceToHost);
        if (nhi) cudaMemcpy(stage_shi_.data(), shi, nhi * record_bytes_,
                            cudaMemcpyDeviceToHost);
        MPI_Sendrecv(stage_shi_.data(), nhi * record_bytes_, MPI_BYTE,
                     d_hi, 30 + axis,
                     stage_rlo_.data(), r.n_lo * record_bytes_, MPI_BYTE,
                     s_lo, 30 + axis, cart_, MPI_STATUS_IGNORE);
        MPI_Sendrecv(stage_slo_.data(), nlo * record_bytes_, MPI_BYTE,
                     d_lo, 40 + axis,
                     stage_rhi_.data(), r.n_hi * record_bytes_, MPI_BYTE,
                     s_hi, 40 + axis, cart_, MPI_STATUS_IGNORE);
        if (r.n_lo) cudaMemcpy(r.lo, stage_rlo_.data(),
                               r.n_lo * record_bytes_, cudaMemcpyHostToDevice);
        if (r.n_hi) cudaMemcpy(r.hi, stage_rhi_.data(),
                               r.n_hi * record_bytes_, cudaMemcpyHostToDevice);
    }

    MPI_Comm   cart_;
    RouteTable rt_;
    cudaStream_t s_;
    Particle*  rlo_ = nullptr;
    Particle*  rhi_ = nullptr;
    Index      cap_ = 0;
    std::size_t record_bytes_ = sizeof(Particle);
    std::vector<std::byte> stage_slo_, stage_shi_, stage_rlo_, stage_rhi_;
    NodeNccl*  nccl_ = nullptr;
};
static_assert(AxisExchanger<HybridExchange>);

} // namespace dsmc
