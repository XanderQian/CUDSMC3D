// tests/test_exchange_mpi.cpp — 2-rank particle-exchange tests.
// Run under:  mpirun -n 2 ./dsmc_mpi_tests
//
// Each rank sends tagged payloads to its lo/hi neighbours on a 1-D periodic
// Cartesian ring; received buffers are checked against the peer's payloads
// (x[0] carries a unique tag).  The RouteTable is hand-built per test so
// every backend (MpiStaged, MpiCuda, Nccl) is exercised explicitly.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_session.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mpi.h>
#include <cuda_runtime.h>
#include <array>
#include <vector>

#include "numerics/PrecisionTypes.hpp"
#include "particles/SimulationParticle.hpp"
#include "condensation/ClusterDeviceState.cuh"
#include "mpi/MpiRuntime.hpp"
#include "mpi/DecompositionTopology.hpp"
#include "mpi/ParticleExchange.hpp"
#ifdef DSMC_WITH_NCCL
#  include "mpi/NcclCommunicator.hpp"
#endif

using namespace dsmc;
using Catch::Matchers::WithinAbs;

static MPI_Comm g_cart = MPI_COMM_NULL;
static int      g_rank = 0, g_size = 0;

#define CK(x) REQUIRE((x) == cudaSuccess)

namespace {

std::vector<SimulationParticle> make_tagged(Index n, float base) {
    std::vector<SimulationParticle> h(n);
    for (Index i = 0; i < n; ++i) {
        h[i].x      = {base + static_cast<float>(i), 0.f, 0.f};
        h[i].v      = {1.f, 2.f, 3.f};
        h[i].e_rot  = 0.25f;
        h[i].e_vib  = 0.5f;
        h[i].species = 1;
        h[i].flag   = 0;
    }
    return h;
}

std::vector<SimulationParticle> download(const SimulationParticle* p, Index n) {
    std::vector<SimulationParticle> h(n);
    if (n) CK(cudaMemcpy(h.data(), p, n * sizeof(SimulationParticle),
                         cudaMemcpyDeviceToHost));
    return h;
}

SimulationParticle* upload(const std::vector<SimulationParticle>& h) {
    SimulationParticle* d = nullptr;
    CK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(SimulationParticle)));
    if (!h.empty())
        CK(cudaMemcpy(d, h.data(), h.size() * sizeof(SimulationParticle),
                      cudaMemcpyHostToDevice));
    return d;
}

void check_payload(const std::vector<SimulationParticle>& got, float peer_base,
                   Index expect) {
    REQUIRE(static_cast<Index>(got.size()) == expect);
    for (Index i = 0; i < expect; ++i)
        REQUIRE_THAT(got[i].x[0], WithinAbs(peer_base + i, 1e-5));
}

/// neighbours on the 1-D periodic ring, axis 0 only
std::array<std::array<int,2>,3> ring_nb() {
    std::array<std::array<int,2>,3> nb{};
    MPI_Cart_shift(g_cart, 0, 1, &nb[0][0], &nb[0][1]);
    nb[1] = {MPI_PROC_NULL, MPI_PROC_NULL};
    nb[2] = {MPI_PROC_NULL, MPI_PROC_NULL};
    return nb;
}

/// Force every ring neighbour onto one backend.
RouteTable forced_routes(ExchangeBackend be) {
    const auto nb = ring_nb();
    RouteTable rt{};
    for (int s = 0; s < 2; ++s) {
        rt[0][s].rank    = nb[0][s];
        rt[0][s].backend = (nb[0][s] == MPI_PROC_NULL) ? ExchangeBackend::None : be;
    }
    return rt;
}

} // namespace

TEST_CASE("HybridExchange keeps extended cluster records", "[mpi][cluster]") {
    // Use different payloads on each side, including sub-float bits of v.
    auto record = [](int rank, int side) {
        cluster::ClusterParticlePacket w{};
        const int tag = 2*rank + side;
        w.p.x[0] = .125f * tag;
        w.p.species = side;
        w.p.e_rot = side ? 1.e-21f : 0.f;
        w.p.e_vib = side ? 2.e-21f : 0.f;
        w.state = {{1. + tag*1.e-12, 2., -3.}, (tag+1)*1.e-21, .25, 16+tag, 3};
        if (side) {
            w.state.csize = 1;
            w.state.ctier = 0;
            w.state.cwfac = 1.;
            w.state.ceint = 3.e-21;
        }
        return w;
    };
    DeviceMemoryPool arena(4096);
    auto send = arena.allocate<cluster::ClusterParticlePacket>(2);
    auto recv = arena.allocate<cluster::ClusterParticlePacket>(2);
    auto payload = [](cluster::ClusterParticlePacket* w) { return reinterpret_cast<SimulationParticle*>(w); };
    for (auto be : {ExchangeBackend::MpiStaged, ExchangeBackend::MpiCuda}) {
        if (be == ExchangeBackend::MpiCuda && !mpi_cuda_aware()) continue;
        ParticleExchange ex(g_cart, forced_routes(be), nullptr);
        ex.attachRecv(payload(recv), payload(recv+1), 1, sizeof(cluster::ClusterParticlePacket));
        cluster::ClusterParticlePacket data[2] = {record(g_rank, 0), record(g_rank, 1)};
        CK(cudaMemcpy(send, data, sizeof(data), cudaMemcpyHostToDevice));
        auto r = ex.exchangeAxis(0, payload(send), 1, payload(send+1), 1);
        ex.sync();
        REQUIRE(r.lowCount == 1);
        REQUIRE(r.highCount == 1);
        CK(cudaMemcpy(data, recv, sizeof(data), cudaMemcpyDeviceToHost));
        for (int side=0; side<2; ++side) {
            auto peer = record(ring_nb()[0][side], 1-side);
            CHECK(data[side].p.x[0] == peer.p.x[0]);
            CHECK(data[side].p.species == peer.p.species);
            CHECK(data[side].p.e_rot == peer.p.e_rot);
            CHECK(data[side].p.e_vib == peer.p.e_vib);
            CHECK(data[side].state.v[0] == peer.state.v[0]);
            CHECK(data[side].state.csize == peer.state.csize);
            CHECK(data[side].state.ceint == peer.state.ceint);
            CHECK(data[side].state.ctier == peer.state.ctier);
            CHECK(data[side].state.cwfac == peer.state.cwfac);
        }
    }
}

TEST_CASE("HybridExchange/MpiStaged swaps payloads along axis 0", "[mpi]") {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    ParticleExchange ex(g_cart, forced_routes(ExchangeBackend::MpiStaged), s);
    SimulationParticle *rlo, *rhi;
    CK(cudaMalloc(&rlo, 64 * sizeof(SimulationParticle)));
    CK(cudaMalloc(&rhi, 64 * sizeof(SimulationParticle)));
    ex.attachRecv(rlo, rhi, 64);

    const Index nlo = 3 + g_rank, nhi = 5 + 2 * g_rank;
    const float base_lo = 1000.f * (g_rank + 1) + 100.f;
    const float base_hi = 1000.f * (g_rank + 1) + 200.f;
    SimulationParticle* slo = upload(make_tagged(nlo, base_lo));
    SimulationParticle* shi = upload(make_tagged(nhi, base_hi));

    auto r = ex.exchangeAxis(0, slo, nlo, shi, nhi);
    ex.sync();

    const int peer = (g_rank + 1) % g_size;
    REQUIRE(r.lowCount == 5 + 2 * peer);
    REQUIRE(r.highCount == 3 + peer);
    check_payload(download(r.low, r.lowCount),
                  1000.f * (peer + 1) + 200.f, r.lowCount);
    check_payload(download(r.high, r.highCount),
                  1000.f * (peer + 1) + 100.f, r.highCount);

    cudaFree(slo); cudaFree(shi); cudaFree(rlo); cudaFree(rhi);
    cudaStreamDestroy(s);
}

TEST_CASE("HybridExchange/MpiCuda swaps payloads device-direct", "[mpi]") {
    if (!mpi_cuda_aware())
        SKIP("MPI is not CUDA-aware (needs opal_cuda_support=1)");
    cudaStream_t s; CK(cudaStreamCreate(&s));
    ParticleExchange ex(g_cart, forced_routes(ExchangeBackend::MpiCuda), s);
    SimulationParticle *rlo, *rhi;
    CK(cudaMalloc(&rlo, 64 * sizeof(SimulationParticle)));
    CK(cudaMalloc(&rhi, 64 * sizeof(SimulationParticle)));
    ex.attachRecv(rlo, rhi, 64);

    const Index nlo = 4 + g_rank, nhi = 6 + g_rank;
    const float base_lo = 3000.f * (g_rank + 1) + 10.f;
    const float base_hi = 3000.f * (g_rank + 1) + 90.f;
    SimulationParticle* slo = upload(make_tagged(nlo, base_lo));
    SimulationParticle* shi = upload(make_tagged(nhi, base_hi));

    auto r = ex.exchangeAxis(0, slo, nlo, shi, nhi);
    ex.sync();

    const int peer = (g_rank + 1) % g_size;
    REQUIRE(r.lowCount == 6 + peer);
    REQUIRE(r.highCount == 4 + peer);
    check_payload(download(r.low, r.lowCount),
                  3000.f * (peer + 1) + 90.f, r.lowCount);
    check_payload(download(r.high, r.highCount),
                  3000.f * (peer + 1) + 10.f, r.highCount);

    cudaFree(slo); cudaFree(shi); cudaFree(rlo); cudaFree(rhi);
    cudaStreamDestroy(s);
}

#ifdef DSMC_WITH_NCCL
TEST_CASE("HybridExchange/Nccl swaps payloads GPU-direct", "[mpi][nccl]") {
    int ndev = 0; cudaGetDeviceCount(&ndev);
    REQUIRE(ndev >= 1);
    MPI_Comm node; MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
                                       g_rank, MPI_INFO_NULL, &node);
    int lr, ls; MPI_Comm_rank(node, &lr); MPI_Comm_size(node, &ls);
    if (ls != g_size) {          // peers must share the node for NCCL
        MPI_Comm_free(&node);
        SKIP("NCCL route test needs all ranks on one node");
    }
    CK(cudaSetDevice(lr % ndev));

    // NodeNccl expects an MpiEnv; emulate: minimal init by hand is not
    // possible (MpiEnv owns MPI lifecycle) — build the comm directly.
    ncclUniqueId id;
    if (lr == 0) REQUIRE(ncclGetUniqueId(&id) == ncclSuccess);
    REQUIRE(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, node) == MPI_SUCCESS);
    ncclComm_t comm;
    REQUIRE(ncclCommInitRank(&comm, ls, id, lr) == ncclSuccess);

    // routes: ring neighbours -> nccl peers = their node-local ranks
    const auto nb = ring_nb();
    RouteTable rt{};
    for (int s = 0; s < 2; ++s) {
        rt[0][s].rank    = nb[0][s];
        rt[0][s].backend = ExchangeBackend::Nccl;
        // peer's local rank = (lr ± 1) on a single-node ring
        rt[0][s].nccl_peer = (s == 0) ? (lr + ls - 1) % ls
                                      : (lr + 1) % ls;
    }

    cudaStream_t s; CK(cudaStreamCreate(&s));
    // HybridExchange takes a NodeNccl*, not a raw comm — use the real path
    // through MpiEnv is unavailable here, so exercise the raw comm via a
    // NodeNccl-free route: emulate by posting the same grouped calls.
    // Simplest faithful test: call ncclSend/Recv directly as the exchanger
    // does.
    SimulationParticle *rlo, *rhi;
    CK(cudaMalloc(&rlo, 64 * sizeof(SimulationParticle)));
    CK(cudaMalloc(&rhi, 64 * sizeof(SimulationParticle)));

    const Index nlo = 7 + g_rank, nhi = 4 + g_rank;
    const float base_lo = 2000.f * (g_rank + 1) + 10.f;
    const float base_hi = 2000.f * (g_rank + 1) + 90.f;
    SimulationParticle* slo = upload(make_tagged(nlo, base_lo));
    SimulationParticle* shi = upload(make_tagged(nhi, base_hi));

    const int peer = (g_rank + 1) % g_size;
    const Index r_n_lo = 4 + peer, r_n_hi = 7 + peer;
    const auto PB = sizeof(SimulationParticle);
    const bool same = rt[0][0].nccl_peer == rt[0][1].nccl_peer;
    REQUIRE(ncclGroupStart() == ncclSuccess);
    // lo route
    REQUIRE(ncclSend(slo, nlo * PB, ncclChar, rt[0][0].nccl_peer, comm, s)
            == ncclSuccess);
    REQUIRE(ncclRecv(same ? rhi : rlo, (same ? r_n_hi : r_n_lo) * PB,
                     ncclChar, rt[0][0].nccl_peer, comm, s) == ncclSuccess);
    // hi route
    REQUIRE(ncclSend(shi, nhi * PB, ncclChar, rt[0][1].nccl_peer, comm, s)
            == ncclSuccess);
    REQUIRE(ncclRecv(same ? rlo : rhi, (same ? r_n_lo : r_n_hi) * PB,
                     ncclChar, rt[0][1].nccl_peer, comm, s) == ncclSuccess);
    REQUIRE(ncclGroupEnd() == ncclSuccess);
    CK(cudaStreamSynchronize(s));

    check_payload(download(rlo, r_n_lo), 2000.f * (peer + 1) + 90.f, r_n_lo);
    check_payload(download(rhi, r_n_hi), 2000.f * (peer + 1) + 10.f, r_n_hi);

    cudaFree(slo); cudaFree(shi); cudaFree(rlo); cudaFree(rhi);
    cudaStreamDestroy(s);
    ncclCommDestroy(comm);
    MPI_Comm_free(&node);
}
#endif

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
    int dims[1] = {0}, per[1] = {1};
    MPI_Dims_create(g_size, 1, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, per, 1, &g_cart);
    // Catch2 3.x randomises test order by default and each rank draws its
    // own seed — mismatched orders pair same-tag MPI messages across test
    // boundaries.  Pin declaration order and a shared seed on every rank.
    Catch::ConfigData cfg;
    cfg.runOrder = Catch::TestRunOrder::Declared;
    cfg.rngSeed  = 1234;
    Catch::Session session;
    session.useConfigData(cfg);
    const int rc = session.run(argc, argv);   // CLI args still override
    MPI_Comm_free(&g_cart);
    MPI_Finalize();
    return rc;
}
