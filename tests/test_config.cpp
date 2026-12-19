// tests/test_config.cpp — YAML loading: species table, bc validation, flux.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstdio>
#include <fstream>
#include <string>

#include "numerics/PrecisionTypes.hpp"
#include "io/SimulationConfig.hpp"
#include "kinetics/GasSpecies.hpp"

using namespace dsmc;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

std::string write_tmp(const std::string& body) {
    const std::string path = "/tmp/dsmc_test_cfg.yaml";
    std::ofstream o(path);
    o << body;
    return path;
}

const char* kBase = R"yaml(
domain:
  lo: [0,0,0]
  hi: [1,1,1]
  cells: [8,8,8]
gas:
  species:
    - {name: N2, frac: 0.8}
    - {name: O2, frac: 0.2}
  t0: 300
  n0: 1.0e20
boundaries:
  x-: {type: inlet, T: 300, vel: [500, 0, 0], n_in: 1.0e20}
  x+: {type: outlet}
  y-: {type: wall_diffuse, T: 300}
  y+: {type: wall_diffuse, T: 300}
  z-: {type: wall_diffuse, T: 300}
  z+: {type: wall_diffuse, T: 300}
run:
  steps: 10
  collision_model: vss
)yaml";

} // namespace

TEST_CASE("config: multi-species sequence builds cdf + mixture means",
          "[config]") {
    auto r = SimulationConfig::load(write_tmp(kBase));
    REQUIRE(r.has_value());
    const auto& g = r->gas;
    REQUIRE(g.n == 2);
    REQUIRE_THAT(g.cdf[0], WithinAbs(0.8, 1e-9));
    REQUIRE_THAT(g.cdf[1], WithinAbs(1.0, 1e-12));
    REQUIRE_THAT(g.mass_avg,
                 WithinRel(0.8 * preset::N2.mass + 0.2 * preset::O2.mass,
                           1e-12));
    REQUIRE(g.sp[1].omega == preset::O2.omega);
    REQUIRE(r->bc_kind[0] == BoundaryKind::Inlet);
    REQUIRE(r->bc_kind[1] == BoundaryKind::Outlet);
    REQUIRE(r->collision_model == "vss");
}

TEST_CASE("config: species overrides preset fields", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2, mass: 5.0e-26, zeta_vib: 0.0}
boundaries:
  x-: {type: periodic}
  x+: {type: periodic}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE(r.has_value());
    REQUIRE(r->gas.n == 1);
    REQUIRE_THAT(r->gas.sp[0].mass, WithinAbs(5.0e-26, 1e-30));
    REQUIRE(r->gas.sp[0].zeta_vib == 0.0);
    REQUIRE(r->gas.sp[0].omega == preset::N2.omega);   // preset kept
}

TEST_CASE("config: unknown species needs mass+d_ref", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: Xe}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE_FALSE(r.has_value());
}

TEST_CASE("config: one-sided periodic is rejected", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
boundaries:
  x-: {type: periodic}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE_FALSE(r.has_value());
}

TEST_CASE("config: surfaces parse into SurfTable", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
boundaries:
  x-: {type: periodic}
  x+: {type: periodic}
surfaces:
  - {type: sphere,    center: [0.5, 0.5, 0.5], radius: 0.1, T: 500, alpha: 0.7}
  - {type: ellipsoid, center: [0.2, 0.2, 0.2], axes: [0.05, 0.1, 0.02],
     quaternion: [0.7071, 0, 0, 0.7071]}
  - {type: circle,    center: [0.8, 0.8, 0.0], radius: 0.05,
     vel: [10, 0, 0], omega: [0, 0, 1000]}
  - {type: ellipse,   center: [0.3, 0.7, 0.0], axes: [0.1, 0.02], angle: 45}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE(r.has_value());
    const auto& s = r->surf;
    REQUIRE(s.n == 4);
    REQUIRE(s.body[0].shape ==
            static_cast<std::uint8_t>(SurfaceShape::Sphere));
    REQUIRE_THAT(s.body[0].inv_axes2[0], WithinAbs(100.f, 1e-3));
    REQUIRE_THAT(s.body[0].T, WithinAbs(500.f, 1e-6));
    REQUIRE_THAT(s.body[0].alpha, WithinAbs(0.7f, 1e-6));
    // circle/ellipse are z-extruded: inv_axes2[2] == 0
    REQUIRE(s.body[2].inv_axes2[2] == 0.f);
    REQUIRE(s.body[3].inv_axes2[2] == 0.f);
    // ellipse angle=45 deg -> quat (cos22.5, 0, 0, sin22.5)
    REQUIRE_THAT(s.body[3].quat[0], WithinAbs(0.92388f, 1e-4));
    REQUIRE_THAT(s.body[3].quat[3], WithinAbs(0.38268f, 1e-4));
    REQUIRE_THAT(s.body[1].max_axis, WithinAbs(0.1f, 1e-6));
    // prescribed rigid motion: vel / omega on the circle body
    REQUIRE_THAT(s.body[2].vel[0], WithinAbs(10.f, 1e-6));
    REQUIRE_THAT(s.body[2].omega[2], WithinAbs(1000.f, 1e-3));
    REQUIRE_THAT(s.body[0].omega[0], WithinAbs(0.f, 1e-9));   // default zero
}

TEST_CASE("config: bad surfaces are rejected", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: cone, radius: 0.1}
)yaml";
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(y)).has_value());
    const std::string y2 = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: sphere, radius: -1}
)yaml";
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(y2)).has_value());
}

TEST_CASE("inlet_flux: u_n=0 gives n*sigma/sqrt(2pi)", "[config]") {
    const Real n = 1e20, T = 300, m = preset::N2.mass;
    const Real expect = n * std::sqrt(kBoltzmann * T / m)
                        / std::sqrt(2.0 * M_PI);
    REQUIRE_THAT(inlet_flux(n, T, m, 0.0), WithinRel(expect, 1e-9));
    // positive drift raises the flux
    REQUIRE(inlet_flux(n, T, m, 200.0) > expect);
}

TEST_CASE("config: free rigid-body surface fields", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: sphere, center: [0.5, 0.5, 0.5], radius: 0.1,
     mass: 2.0, free_trans: [1,1,1], free_rot: [0,0,0]}
  - {type: ellipsoid, center: [0.2, 0.2, 0.2], axes: [0.05, 0.1, 0.02],
     mass: 3.0, inertia: [0.1, 0.2, 0.3]}
  - {type: sphere, center: [0.8, 0.8, 0.8], radius: 0.1,
     mass: -1.0}
)yaml";
    // negative mass must be rejected
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(y)).has_value());

    const std::string y2 = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: sphere, center: [0.5, 0.5, 0.5], radius: 0.1,
     mass: 2.0, free_trans: [1,1,1], free_rot: [0,0,0]}
  - {type: ellipsoid, center: [0.2, 0.2, 0.2], axes: [0.05, 0.1, 0.02],
     mass: 3.0, inertia: [0.1, 0.2, 0.3]}
  - {type: circle, center: [0.8, 0.8, 0.0], radius: 0.05,
     mass: 1.0}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y2));
    REQUIRE(r.has_value());
    const auto& s = r->surf;
    REQUIRE(s.n == 3);
    // sphere: auto-inertia 2/5*m*r^2 = 2/5*2*0.01 = 8e-3
    REQUIRE_THAT(s.body[0].inertia[0], WithinAbs(8e-3f, 1e-6));
    REQUIRE(s.body[0].free_t[0] == 1.f);
    REQUIRE(s.body[0].free_r[0] == 0.f);
    // ellipsoid: explicit inertia vector kept verbatim
    REQUIRE_THAT(s.body[1].inertia[1], WithinAbs(0.2f, 1e-6));
    REQUIRE(s.body[1].free_r[1] == 1.f);           // masks default to all-1
    // circle: auto-inertia m*r^2/2 = 1.25e-3 on all axes
    REQUIRE_THAT(s.body[2].inertia[2], WithinAbs(1.25e-3f, 1e-6));
    // mass <= 0 (absent) keeps the prescribed/static semantics
    REQUIRE(s.body[0].mass == 2.f);
    // contact parameters default to restitution 0.9 / friction 0.3
    REQUIRE(s.body[0].rest == 0.9f);
    REQUIRE(s.body[0].mu == 0.3f);
}

TEST_CASE("config: contact restitution/friction parse and validate", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: sphere, center: [0.5, 0.5, 0.5], radius: 0.1,
     mass: 1.0, restitution: 0.5, friction: 0.0}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE(r.has_value());
    REQUIRE(r->surf.body[0].rest == 0.5f);
    REQUIRE(r->surf.body[0].mu == 0.f);

    const std::string bad = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: sphere, center: [0.5, 0.5, 0.5], radius: 0.1, restitution: 1.5}
)yaml";
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(bad)).has_value());
}

TEST_CASE("config: stl surface parses and builds its SDF", "[config]") {
    // unit cube [-0.5,0.5]^3, 12 facets, ascii STL
    const std::string stl_path = "/tmp/dsmc_test_cube.stl";
    {
        std::ofstream o(stl_path);
        o << "solid cube\n";
        const float a = -0.5f, b = 0.5f;
        const float T[36][3] = {
            {b,a,a},{b,b,a},{b,b,b}, {b,a,a},{b,b,b},{b,a,b},
            {a,a,a},{a,b,b},{a,b,a}, {a,a,a},{a,a,b},{a,b,b},
            {a,b,a},{a,b,b},{b,b,b}, {a,b,a},{b,b,b},{b,b,a},
            {a,a,a},{b,a,a},{b,a,b}, {a,a,a},{b,a,b},{a,a,b},
            {a,a,b},{b,a,b},{b,b,b}, {a,a,b},{b,b,b},{a,b,b},
            {a,a,a},{a,b,a},{b,b,a}, {a,a,a},{b,b,a},{b,a,a}};
        for (int f = 0; f < 12; ++f) {
            o << "facet normal 0 0 0\n outer loop\n";
            for (int v = 0; v < 3; ++v)
                o << "  vertex " << T[3*f+v][0] << " " << T[3*f+v][1]
                  << " " << T[3*f+v][2] << "\n";
            o << " endloop\nendfacet\n";
        }
        o << "endsolid cube\n";
    }
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: stl, file: /tmp/dsmc_test_cube.stl, sdf_dx: 0.25,
     center: [0.5, 0.5, 0.5], T: 400, alpha: 1.0}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE(r.has_value());
    REQUIRE(r->surf.n == 1);
    const auto& b = r->surf.body[0];
    REQUIRE(b.shape == static_cast<std::uint8_t>(SurfaceShape::Stl));
    REQUIRE(b.mesh == 0);
    REQUIRE(r->stl.size() == 1);
    REQUIRE(b.ntris == 12);
    REQUIRE(b.sdf_n[0] == 7);                    // 1.0/0.25 + 2 pad + 1
    REQUIRE_THAT(b.sdf_dx, WithinAbs(0.25f, 1e-7));
    REQUIRE_THAT(b.max_axis, WithinAbs(0.86603f, 1e-4));
    REQUIRE_THAT(b.T, WithinAbs(400.f, 1e-6));
    // centre of the cube must be inside (negative SDF)
    const float mid[3] = {0.f, 0.f, 0.f};
    CHECK(r->stl[0].level(mid) < 0.f);
}

TEST_CASE("config: amr block parses quadtree/octree knobs and boxes", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
amr:
  max_level: 3
  max_cells: 4096
  every: 50
  surf_level: 2
  surf_band: 2.0
  kn_split: 1.2
  kn_merge: 0.4
  min_ppc: 12
  boxes:
    - {lo: [0.1, 0.2, 0.3], hi: [0.5, 0.6, 0.7], level: 2}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE(r.has_value());
    REQUIRE(r->amr.on);
    CHECK(r->amr.max_level == 3);
    CHECK(r->amr.max_cells == 4096);
    CHECK(r->amr.every == 50);
    CHECK(r->amr.surf_level == 2);
    CHECK_THAT(r->amr.surf_band, WithinAbs(2.0, 1e-9));
    CHECK_THAT(r->amr.kn_split,  WithinAbs(1.2, 1e-9));
    CHECK_THAT(r->amr.kn_merge,  WithinAbs(0.4, 1e-9));
    CHECK(r->amr.min_ppc == 12);
    REQUIRE(r->amr.n_boxes == 1);
    CHECK(r->amr.boxes[0].level == 2);
    CHECK_THAT(r->amr.boxes[0].lo[0], WithinAbs(0.1f, 1e-6f));
    CHECK_THAT(r->amr.boxes[0].hi[2], WithinAbs(0.7f, 1e-6f));
}


TEST_CASE("config: free stl body needs explicit inertia", "[config]") {
    const std::string y = R"yaml(
domain: {lo: [0,0,0], hi: [1,1,1], cells: [4,4,4]}
gas:
  species: {name: N2}
surfaces:
  - {type: stl, file: /tmp/dsmc_test_cube.stl, center: [0.5, 0.5, 0.5],
     mass: 1e-12}
)yaml";
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(y)).has_value());
}

TEST_CASE("config: balance block parses and validates", "[config]") {
    const std::string y = std::string(kBase) + R"yaml(
balance: {every: 500, thresh: 1.3, grow: 1.5, leaf_w: 4.0}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE(r.has_value());
    REQUIRE(r->bal.on);
    CHECK(r->bal.every == 500);
    CHECK_THAT(r->bal.thresh, WithinAbs(1.3, 1e-12));
    CHECK_THAT(r->bal.grow,   WithinAbs(1.5, 1e-12));
    CHECK_THAT(r->bal.leaf_w, WithinAbs(4.0, 1e-12));

    // balance off by default
    auto r0 = SimulationConfig::load(write_tmp(kBase));
    REQUIRE(r0.has_value());
    REQUIRE_FALSE(r0->bal.on);

    // invalid knobs rejected
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(
        std::string(kBase) + "balance: {every: 0}\n")).has_value());
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(
        std::string(kBase) + "balance: {every: 10, thresh: 0.5}\n"))
        .has_value());
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(
        std::string(kBase) + "balance: {every: 10, grow: 0.5}\n"))
        .has_value());
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(
        std::string(kBase) + "balance: {every: 10, leaf_w: -1}\n"))
        .has_value());
}

TEST_CASE("config: forcing window/ramp/stripes parse + validate", "[config]") {
    const std::string y = std::string(kBase) + R"yaml(
forcing: {nmodes: 8, kmin: 1.0, kmax: 2.0, chi: 0.0, eps: 1.0e8,
          every: 1, window: [0, 30000], ramp: 1000, stripes: 4}
)yaml";
    auto r = SimulationConfig::load(write_tmp(y));
    REQUIRE(r.has_value());
    REQUIRE(r->fc.on);
    CHECK(r->fc.t0 == 0);
    CHECK(r->fc.t1 == 30000);
    CHECK(r->fc.ramp == 1000);
    CHECK(r->fc.stripes == 4);

    // defaults: no window -> always on after t0
    const std::string y0 = std::string(kBase) +
        "forcing: {nmodes: 4, kmin: 1, kmax: 2, eps: 1e8}\n";
    auto r0 = SimulationConfig::load(write_tmp(y0));
    REQUIRE(r0.has_value());
    CHECK(r0->fc.t0 == 0);
    CHECK(r0->fc.t1 == -1);
    CHECK(r0->fc.ramp == 0);
    CHECK(r0->fc.stripes == 0);

    // t1 <= t0, malformed window, negative ramp/stripes all rejected
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(std::string(kBase) +
        "forcing: {nmodes: 4, kmin: 1, kmax: 2, eps: 1e8, "
        "window: [30000, 0]}\n")).has_value());
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(std::string(kBase) +
        "forcing: {nmodes: 4, kmin: 1, kmax: 2, eps: 1e8, "
        "window: [5]}\n")).has_value());
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(std::string(kBase) +
        "forcing: {nmodes: 4, kmin: 1, kmax: 2, eps: 1e8, "
        "ramp: -1}\n")).has_value());
    REQUIRE_FALSE(SimulationConfig::load(write_tmp(std::string(kBase) +
        "forcing: {nmodes: 4, kmin: 1, kmax: 2, eps: 1e8, "
        "stripes: -1}\n")).has_value());
}

TEST_CASE("Cluster YAML defaults, uniform override and validation", "[cluster]") {
    const std::string domain = "domain: {hi: [1,1,1]}\n";
    auto base = SimulationConfig::load(write_tmp(domain + "cluster: {}\n"));
    REQUIRE(base);
    CHECK(base->cluster.on);
    CHECK_FALSE(base->cluster.tiered);
    CHECK(base->cluster.nucleation_kernel == cluster::NucleationKernel::Tce);
    CHECK(base->cluster.Ecut_factor == 2.);
    CHECK(base->cluster.ereg_factor == 1.);
    CHECK(base->csd_stations.empty());
    auto cut = SimulationConfig::load(write_tmp(domain + "cluster: {nucleation_kernel: cutoff, Ecut_factor: 3}\n"));
    REQUIRE(cut);
    CHECK(cut->cluster.nucleation_kernel == cluster::NucleationKernel::Cutoff);
    CHECK(cut->cluster.Ecut_factor == 3.);
    auto reg = SimulationConfig::load(write_tmp(domain +
        "cluster:\n  nucleation_kernel: regularized\n  ereg_factor: .75\n"
        "  csd_stations:\n    - {name: z1D, x: 0.000726, dx: 0.00005, r_max: 0.00025, r_bins: 4}\n"));
    REQUIRE(reg);
    CHECK(reg->cluster.nucleation_kernel == cluster::NucleationKernel::Regularized);
    CHECK(reg->cluster.ereg_factor == .75);
    REQUIRE(reg->csd_stations.size() == 1);
    CHECK(reg->csd_stations.front().name == "z1D");
    CHECK(reg->csd_stations.front().r_bins == 4);
    CHECK(base->gas.sp[0].mass == 6.6335e-26);
    CHECK(base->gas.mass_avg == base->cluster.m1);
    CHECK(base->gas.zeta_rot_avg == 0.);
    auto disabled = SimulationConfig::load(write_tmp(domain + "cluster: {enabled: false}\n"));
    REQUIRE(disabled);
    CHECK_FALSE(disabled->cluster.on);
    CHECK(disabled->gas.sp[0].mass == preset::N2.mass);
    const std::string table = domain +
        "cluster:\n  tier_weights: [1,.5,.25,.125,.125,.125,.125,.125]\n";
    auto custom = SimulationConfig::load(write_tmp(table + "  alpha_int: 0\n  Ps0: 0.4\n"));
    REQUIRE(custom);
    CHECK(custom->cluster.weight(2) == .25);
    CHECK(custom->cluster.alpha_int == 0.);
    CHECK(custom->cluster.Ps0 == .4);
    auto flat = SimulationConfig::load(write_tmp(table + "  uniform_weight: true\n"));
    REQUIRE(flat);
    CHECK(flat->cluster.weight(3) == 1.);
    for (const char* line : {"tier_weights: [1,.1]", "tier_weights: [1,0,0,0,0,0,0,0]",
                             "tier_weights: [1,.1,1,1,1,1,1,1]", "tier_hyst: 1",
                             "alpha_int: 1.1", "Zc: 0", "nucelation: false",
                             "nucleation_kernel: foo", "Ecut_factor: 0", "ereg_factor: -1",
                             "ereg_factor: .nan", "csd_stations: {}",
                             "csd_stations: [{name: a/b, x: .5, dx: 1, r_max: 1}]",
                             "csd_stations: [{name: a, x: .5, dx: 1, r_max: 1, r_bins: 0}]",
                             "csd_stations: [{name: a, x: .5, dx: 0, r_max: 1}]",
                             "csd_stations: [{name: a, x: .5, dx: 1, r_max: 0}]",
                             "csd_stations: [&st {name: z, x: .5, dx: 1, r_max: 1}, *st]"})
        CHECK_FALSE(SimulationConfig::load(write_tmp(domain + "cluster:\n  " + line + "\n")));
}

TEST_CASE("Stage2 cluster species selection and material overrides", "[cluster][stage2][cluster-smoke]") {
    const std::string gas =
        "domain: {hi: [1,1,1]}\ngas:\n  species: [{name: He}, {name: Xe, t_ref: 315}, {name: N2}]\n";
    auto load = [&](std::string opts) {
        return SimulationConfig::load(write_tmp(gas + "cluster: {" + opts + "}\n"));
    };
    auto first = load("");
    REQUIRE(first);
    CHECK(first->cluster.m1 == preset::He.mass);
    CHECK(first->cluster.carrier_efficiency == 1.);
    CHECK_FALSE(first->cluster.extended());
    for (std::string selector : {"Xe", "1"}) {
        auto c = load("condensable_species: " + selector + ", carrier_efficiency: 0.25");
        REQUIRE(c);
        CHECK(c->cluster.condensable_species == 1);
        CHECK(c->cluster.m1 == preset::Xe.mass);
        CHECK(c->cluster.T_ref == 315.);
        CHECK(c->cluster.d_ref == preset::Xe.d_ref);
        CHECK(c->cluster.omega == preset::Xe.omega);
        CHECK(c->gas.sp[0].mass == preset::He.mass);
        CHECK(c->gas.sp[2].zeta_vib == 2.);
        CHECK(c->cluster.carrier_efficiency == .25);
    }
    auto c = load("condensable_species: Xe, m1: 2.19e-25, d_ref: 5.e-10, T_ref: 310, omega: .84, "
                  "three_body_max_size: 8, phase_state: true, sticking_model: zhong_table, "
                  "binding_model: bykov_table, r_offset: 3.76e-10");
    REQUIRE(c);
    CHECK(c->gas.sp[1].mass == 2.19e-25);
    CHECK(c->gas.sp[1].d_ref == 5.e-10);
    CHECK(c->gas.sp[1].t_ref == 310.);
    CHECK(c->gas.sp[1].omega == .84);
    CHECK(c->cluster.r_offset == 3.76e-10);
    CHECK(c->cluster.three_body_max_size == 8);
    CHECK(c->cluster.phase_state);
    CHECK(c->cluster.stick(10,0) == .80);
    CHECK_THAT(c->cluster.removal(13)/1.22e-20, WithinRel(1.,1.e-14));
    for (const char* option : {"condensable_species: 3", "condensable_species: -1",
                               "condensable_species: Ar", "condensable_species: N2",
                               "binding_model: bad", "sticking_model: bad",
                               "carrier_efficiency: -1", "carrier_efficiency: .inf",
                               "r_offset: -1", "three_body_max_size: 1"})
        CHECK_FALSE(load(option));
}
