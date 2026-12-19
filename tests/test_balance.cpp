// tests/test_balance.cpp — Phase-A weighted 1-D product-cut partitioning.
// partition_axis is pure host code (no MPI): weights in, cuts out.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <vector>

#include "numerics/PrecisionTypes.hpp"
#include "mpi/LoadBalancer.hpp"

using namespace dsmc;

namespace {
std::vector<Index> caps_of(Index cap, int P) {
    return std::vector<Index>(static_cast<std::size_t>(P), cap);
}

bool monotone(const std::vector<Index>& c) {
    for (std::size_t i = 1; i < c.size(); ++i)
        if (c[i] < c[i - 1]) return false;
    return true;
}

double slab_w(const std::vector<double>& w, Index a, Index b) {
    double s = 0.0;
    for (Index i = a; i < b; ++i) s += w[i];
    return s;
}
} // namespace

TEST_CASE("partition_axis: uniform weights split evenly", "[balance]") {
    std::vector<double> w(8, 1.0);
    auto caps = caps_of(8, 2);
    const auto c = partition_axis(w.data(), 8, caps.data(), 2);
    REQUIRE(c == std::vector<Index>({0, 4, 8}));
}

TEST_CASE("partition_axis: odd split stays within one cell", "[balance]") {
    std::vector<double> w(9, 1.0);
    auto caps = caps_of(9, 2);
    const auto c = partition_axis(w.data(), 9, caps.data(), 2);
    REQUIRE(c.size() == 3);
    REQUIRE(c.front() == 0);
    REQUIRE(c.back() == 9);
    REQUIRE((c[1] == 4 || c[1] == 5));
}

TEST_CASE("partition_axis: hot spot gets a thin slab", "[balance]") {
    // w = [1,1,10,10,1,1], W=24 -> two slabs of ~12 each
    std::vector<double> w{1,1,10,10,1,1};
    auto caps = caps_of(6, 2);
    const auto c = partition_axis(w.data(), 6, caps.data(), 2);
    REQUIRE(c == std::vector<Index>({0, 3, 6}));
    REQUIRE(slab_w(w, c[0], c[1]) == 12.0);
    REQUIRE(slab_w(w, c[1], c[2]) == 12.0);
}

TEST_CASE("partition_axis: cap clamps a hot slab, deficit rolls on",
          "[balance]") {
    // First cell carries nearly all the weight but slab 0 may hold at
    // most 2 cells -> the cut is clamped and the residual target shifts
    // onto the remaining slabs.
    std::vector<double> w{100,1,1,1,1,1,1,1};
    std::vector<Index> caps{2, 8};
    const auto c = partition_axis(w.data(), 8, caps.data(), 2);
    REQUIRE(c == std::vector<Index>({0, 1, 8}));
    REQUIRE(c[1] - c[0] <= caps[0]);
}

TEST_CASE("partition_axis: infeasible caps return empty", "[balance]") {
    std::vector<double> w(8, 1.0);
    std::vector<Index> caps{1, 1};                 // sum 2 < n=8
    const auto c = partition_axis(w.data(), 8, caps.data(), 2);
    REQUIRE(c.empty());
}

TEST_CASE("partition_axis: zero weights fall back to even split",
          "[balance]") {
    std::vector<double> w(8, 0.0);
    auto caps = caps_of(8, 2);
    const auto c = partition_axis(w.data(), 8, caps.data(), 2);
    REQUIRE(c == std::vector<Index>({0, 4, 8}));
}

TEST_CASE("partition_axis: single rank keeps the whole axis",
          "[balance]") {
    std::vector<double> w(5, 3.0);
    auto caps = caps_of(5, 1);
    const auto c = partition_axis(w.data(), 5, caps.data(), 1);
    REQUIRE(c == std::vector<Index>({0, 5}));
}

TEST_CASE("partition_axis: four slabs stay monotone and within caps",
          "[balance]") {
    // hot block in the middle: {1x8, 10x4, 1x4}
    std::vector<double> w(16, 1.0);
    for (int i = 8; i < 12; ++i) w[i] = 10.0;
    auto caps = caps_of(16, 4);
    const auto c = partition_axis(w.data(), 16, caps.data(), 4);
    REQUIRE(c.size() == 5);
    REQUIRE(c.front() == 0);
    REQUIRE(c.back() == 16);
    REQUIRE(monotone(c));
    // every slab non-empty and inside its cap
    for (int p = 0; p < 4; ++p) {
        REQUIRE(c[p + 1] - c[p] >= 1);
        REQUIRE(c[p + 1] - c[p] <= caps[p]);
    }
    // the hot region must not all land on one rank's slab alone
    double mx = 0.0, tot = 0.0;
    for (int p = 0; p < 4; ++p) {
        const double s = slab_w(w, c[p], c[p + 1]);
        mx = std::max(mx, s);
        tot += s;
    }
    REQUIRE(mx <= 0.6 * tot);
}

TEST_CASE("partition_axis: deterministic across calls", "[balance]") {
    std::vector<double> w{3,1,4,1,5,9,2,6,5,3,5,8};
    auto caps = caps_of(12, 3);
    const auto a = partition_axis(w.data(), 12, caps.data(), 3);
    const auto b = partition_axis(w.data(), 12, caps.data(), 3);
    REQUIRE(a == b);
}
