// tests/test_grid.cpp — Grid: locate, cell_coords inverse, face geometry.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <array>

#include "numerics/PrecisionTypes.hpp"
#include "mesh/CartesianBlock.hpp"

using namespace dsmc;
using Catch::Matchers::WithinAbs;

namespace {

CartesianBlock unit_grid() {
    CartesianBlock g{};
    for (int d = 0; d < 3; ++d) {
        g.glo[d] = 0; g.ghi[d] = 1;
        g.lo[d]  = 0; g.hi[d]  = 1;
        g.dx[d]  = 0.25; g.inv_dx[d] = 4.0;
        g.n_local[d] = 4; g.n_global[d] = 4; g.i0[d] = 0;
    }
    g.n_cells = 64;
    g.cell_vol = 0.25 * 0.25 * 0.25;
    return g;
}

} // namespace

TEST_CASE("locate: interior points map to cells", "[grid]") {
    const auto g = unit_grid();
    REQUIRE(g.locate({0.1f, 0.1f, 0.1f}) ==
            linear_index({0,0,0}, g.n_local));
    REQUIRE(g.locate({0.3f, 0.3f, 0.3f}) ==
            linear_index({1,1,1}, g.n_local));
    REQUIRE(g.locate({0.99f, 0.99f, 0.99f}) ==
            linear_index({3,3,3}, g.n_local));
}

TEST_CASE("locate: out-of-block returns -1", "[grid]") {
    const auto g = unit_grid();
    REQUIRE(g.locate({1.01f, 0.5f, 0.5f}) == -1);
    REQUIRE(g.locate({-0.01f, 0.5f, 0.5f}) == -1);
    // negative coordinate must floor, not truncate toward zero
    REQUIRE(g.locate({-0.3f, 0.5f, 0.5f}) == -1);
}

TEST_CASE("locate/cell_coords are inverse", "[grid]") {
    const auto g = unit_grid();
    for (Index c = 0; c < g.n_cells; ++c) {
        std::array<Index,3> cc{};
        g.cell_coords(c, cc.data());
        REQUIRE(linear_index(cc, g.n_local) == c);
    }
}

TEST_CASE("face geometry", "[grid]") {
    const auto g = unit_grid();
    REQUIRE_THAT(g.face_pos(0), WithinAbs(0.0, 1e-12));   // x- plane
    REQUIRE_THAT(g.face_pos(1), WithinAbs(1.0, 1e-12));   // x+ plane
    REQUIRE_THAT(g.face_area(0), WithinAbs(1.0, 1e-12));  // dy*dz
    REQUIRE_THAT(g.face_area(4), WithinAbs(1.0, 1e-12));  // dx*dy
}
