// io/config.cpp — YAML configuration loading (yaml-cpp) + inlet flux helper.
//
// gas.species accepts either a single map (one species, backward compatible)
// or a sequence of maps (multi-species). Entries can override numeric
// defaults for N2, O2, Ar, He and, in cluster runs, Xe. Other named
// species require explicit mass and d_ref.

#include <yaml-cpp/yaml.h>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include "io/SimulationConfig.hpp"

namespace dsmc {

namespace {

BoundaryKind parse_kind(const std::string& s) {
    if (s == "wall_diffuse"  || s == "diffuse")   return BoundaryKind::WallDiffuse;
    if (s == "wall_specular" || s == "specular"
                          || s == "symmetry")   return BoundaryKind::WallSpecular;
    if (s == "wall_mixed"    || s == "mixed")     return BoundaryKind::WallMixed;
    if (s == "inlet")                             return BoundaryKind::Inlet;
    if (s == "outlet")                            return BoundaryKind::Outlet;
    if (s == "periodic")                          return BoundaryKind::Periodic;
    if (s == "internal")                          return BoundaryKind::Internal;
    throw std::runtime_error("unknown boundary type: " + s);
}

math::Vector<VReal,3> vec3(const YAML::Node& n, math::Vector<VReal,3> def = {}) {
    if (!n) return def;
    for (int i = 0; i < 3; ++i)
        if (i < static_cast<int>(n.size())) def[i] = n[i].as<VReal>();
    return def;
}

math::Vector<Real,3> vec3r(const YAML::Node& n, math::Vector<Real,3> def = {}) {
    if (!n) return def;
    for (int i = 0; i < 3; ++i)
        if (i < static_cast<int>(n.size())) def[i] = n[i].as<Real>();
    return def;
}

template <typename T>
T get(const YAML::Node& n, const char* key, T def) {
    return n[key] ? n[key].as<T>() : def;
}

constexpr std::array<const char*,6> kFaceNames =
    {"x-", "x+", "y-", "y+", "z-", "z+"};

bool cluster_enabled(const YAML::Node& node) {
    return node && node.IsMap() && get<bool>(node, "enabled", get<bool>(node, "on", true));
}

bool preset_params(const std::string& name, SpeciesParameters& sp, bool clustering) {
    // Xe used to require explicit properties in standard-gas inputs.
    // Keep that validation when the cluster model is disabled.
    if (name == "N2") sp = preset::N2;
    else if (name == "O2") sp = preset::O2;
    else if (name == "Ar") sp = preset::Ar;
    else if (name == "He") sp = preset::He;
    else if (name == "Xe" && clustering) sp = preset::Xe;
    else return false;
    return true;
}

/// One species entry: {name?, frac?, mass?, d_ref?, ...}.
/// Presets supply defaults; every numeric key may be overridden.
SpeciesParameters parse_species(const YAML::Node& sp, std::string& name_out, bool clustering) {
    SpeciesParameters p;
    name_out = get<std::string>(sp, "name", "custom");
    if (sp["name"] && !preset_params(name_out, p, clustering) &&
        (!sp["mass"] || !sp["d_ref"])) {
        throw std::runtime_error(
            "species '" + name_out + "' is not a preset and must define mass and d_ref");
    }
    p.mass     = get<Real>(sp, "mass",     p.mass);
    p.d_ref    = get<Real>(sp, "d_ref",    p.d_ref);
    p.t_ref    = get<Real>(sp, "t_ref",    p.t_ref);
    p.omega    = get<Real>(sp, "omega",    p.omega);
    p.alpha    = get<Real>(sp, "alpha",    p.alpha);
    p.zeta_rot = get<Real>(sp, "zeta_rot", p.zeta_rot);
    p.z_rot    = get<Real>(sp, "z_rot",    p.z_rot);
    p.zeta_vib = get<Real>(sp, "zeta_vib", p.zeta_vib);
    p.z_vib    = get<Real>(sp, "z_vib",    p.z_vib);
    p.t_vib    = get<Real>(sp, "t_vib",    p.t_vib);
    return p;
}

void parse_stations(const YAML::Node& list, SimulationConfig& cfg) {
    if (!list.IsSequence()) throw std::runtime_error("cluster.csd_stations expects a sequence");
    std::set<std::string> names;
    int remaining = std::numeric_limits<int>::max() / cluster::csd_bins;
    for (const auto& row : list) {
        if (!row.IsMap()) throw std::runtime_error("cluster.csd_stations expects maps");
        for (const auto& entry : row) {
            auto k = entry.first.as<std::string>();
            if (k != "name" && k != "x" && k != "dx" && k != "r_max" && k != "r_bins")
                throw std::runtime_error("unknown CSD station option: " + k);
        }
        cluster::SizeDistributionStation st{row["name"].as<std::string>(), row["x"].as<double>(),
                               row["dx"].as<double>(), row["r_max"].as<double>(),
                               get<int>(row, "r_bins", 1)};
        if (st.name.empty() || st.name == "." || st.name == ".." ||
            st.name.find('/') != std::string::npos || st.name.find('\0') != std::string::npos ||
            !names.insert(st.name).second)
            throw std::runtime_error("CSD station needs a unique HDF5 group name");
        if (!std::isfinite(st.x) || !std::isfinite(st.dx) || !std::isfinite(st.r_max) ||
            st.dx <= 0 || st.r_max <= 0 || st.r_bins <= 0 || st.r_bins > remaining ||
            st.x + st.dx / 2 <= cfg.lo[0] || st.x - st.dx / 2 >= cfg.hi[0])
            throw std::runtime_error("invalid CSD station extent or bin count: " + st.name);
        remaining -= st.r_bins;
        cfg.csd_stations.push_back(st);
    }
}

void parse_cluster(const YAML::Node& node, SimulationConfig& cfg, const std::vector<std::string>& names) {
    auto& m = cfg.cluster;
    if (!node.IsMap()) throw std::runtime_error("cluster: expected a map");
    m.on = cluster_enabled(node);
    if (!m.on) return;
    m.tiered = get<bool>(node, "tiered", node["tier_weights"].IsDefined());
    if (get<bool>(node, "uniform_weight", false)) m.tiered = false;
    if (const auto w = node["tier_weights"]) {
        if (!w.IsSequence() || w.size() != cluster::bins)
            throw std::runtime_error("cluster.tier_weights requires 8 entries");
        for (int b = 0; b < cluster::bins; ++b) {
            m.tier_weights[b] = w[b].as<double>();
            if (!(m.tier_weights[b] > 0 &&
                  (b ? m.tier_weights[b] <= m.tier_weights[b-1] : m.tier_weights[b] == 1)))
                throw std::runtime_error("cluster.tier_weights must start at 1, stay positive and never increase");
        }
    }
    for (auto entry : node) {
        const auto key = entry.first.as<std::string>();
        if (key == "on" || key == "enabled" || key == "tier_weights" || key == "tiered" ||
            key == "uniform_weight") continue;
        if (key == "csd_stations") {
            parse_stations(entry.second, cfg);
            continue;
        }
        if (key == "condensable_species") {
            const auto value = entry.second.as<std::string>();
            const auto end = value.data() + value.size();
            int index = -1;
            const auto parsed = std::from_chars(value.data(), end, index);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                index = -1;
                for (int i = 0; i < cfg.gas.n; ++i) {
                    if (names[i] != value) continue;
                    if (index >= 0) throw std::runtime_error("ambiguous condensable_species, use an index");
                    index = i;
                }
            }
            if (index < 0 || index >= cfg.gas.n)
                throw std::runtime_error("unknown cluster.condensable_species: " + value);
            m.condensable_species = index;
            continue;
        }
        if (key == "binding_model") {
            const auto value = entry.second.as<std::string>();
            if (value == "bykov_table") m.binding_model = cluster::BindingEnergyModel::BykovTable;
            else if (value != "drop") throw std::runtime_error("cluster.binding_model expects drop or bykov_table");
            continue;
        }
        if (key == "sticking_model") {
            const auto value = entry.second.as<std::string>();
            if (value == "zhong_table") m.sticking_model = cluster::StickingProbabilityModel::ZhongTable;
            else if (value != "exp") throw std::runtime_error("cluster.sticking_model expects exp or zhong_table");
            continue;
        }
        if (key == "nucleation_kernel") {
            using K = cluster::NucleationKernel;
            const auto value = entry.second.as<std::string>();
            if (value == "tce") m.nucleation_kernel = K::Tce;
            else if (value == "cutoff") m.nucleation_kernel = K::Cutoff;
            else if (value == "regularized") m.nucleation_kernel = K::Regularized;
            else throw std::runtime_error("cluster.nucleation_kernel expects tce, cutoff or regularized");
            continue;
        }
        bool found = false;
        auto field = [&](const char* name, auto& value) {
            if (key != name) return;
            value = entry.second.as<std::remove_reference_t<decltype(value)>>();
            if (!std::isfinite(static_cast<double>(value)))
                throw std::runtime_error("cluster." + key + " must be finite");
            found = true;
        };
#define PARAM(name) field(#name, m.name)
        PARAM(three_body_max_size); PARAM(r_offset); PARAM(phase_state); PARAM(carrier_efficiency);
        PARAM(m1); PARAM(d_ref); PARAM(T_ref); PARAM(omega); PARAM(r0);
        PARAM(D2_K); PARAM(Einf_K); PARAM(nu0); PARAM(kr_a); PARAM(kr_b);
        PARAM(Ecut_factor); PARAM(ereg_factor); PARAM(Zc); PARAM(diss_gamma); PARAM(Ps0);
        PARAM(alpha_s); PARAM(Pcoal); PARAM(alpha_int); PARAM(ema_alpha);
        PARAM(tier_hyst); PARAM(max_size); PARAM(nucleation); PARAM(sticking);
        PARAM(heat_transfer); PARAM(dimer_dissoc); PARAM(evaporation);
        PARAM(coalescence); PARAM(r_eq); PARAM(nu2);
#undef PARAM
        if (!found) throw std::runtime_error("unknown cluster option: " + key);
    }
    auto prob = [](double p) { return p >= 0 && p <= 1; };
    if (!prob(m.alpha_int) || !prob(m.Ps0) || !prob(m.Pcoal) ||
        !prob(m.ema_alpha) || m.ema_alpha == 0 || m.tier_hyst < 0 || m.tier_hyst >= 1)
        throw std::runtime_error("cluster: invalid probability, smoothing or hysteresis");
    if (m.tabulated()) m.D2_K = m.D2() / kBoltzmann;
    if (m.three_body_max_size < 2 || m.r_offset < 0 || m.carrier_efficiency < 0 ||
        m.m1 <= 0 || m.d_ref <= 0 || m.T_ref <= 0 || m.r0 <= 0 ||
        m.D2_K <= 0 || m.Einf_K <= m.D2_K || m.nu0 <= 0 || m.kr_a <= 0 ||
        m.Ecut_factor * m.D2() <= 0 || m.ereg_factor * m.D2() <= 0 ||
        !std::isfinite(m.Ecut_factor * m.D2_K) || !std::isfinite(m.ereg_factor * m.D2_K) ||
        m.Zc < 1 || m.diss_gamma < 0 || m.alpha_s < 0 ||
        m.omega < .5 || m.omega > 1 || m.max_size < 0 || m.r_eq <= 0 || m.nu2 <= 0)
        throw std::runtime_error("cluster: invalid material or kinetic parameters");
}

/// One immersed analytic surface.  YAML:
///   - {type: sphere|circle, center: [x,y,z], radius: r, T, alpha}
///   - {type: ellipsoid, center, axes: [a,b,c], quaternion: [w,x,y,z], T, alpha}
///   - {type: ellipse, center, axes: [a,b], angle: deg, T, alpha}
/// circle/ellipse are extruded along z (inv_axes2[2] = 0).
/// Optional prescribed rigid motion: `vel` = centre-of-mass velocity [m/s]
/// and `omega` = world-frame angular velocity [rad/s], both constant.
/// Two-way coupling: `mass` > 0 turns the body into a FREE rigid body —
/// vel/omega become state variables updated by the gas impulse each step.
/// `inertia` (scalar or [I0,I1,I2]) gives principal moments; when omitted
/// a uniform-solid default is derived from the axes.  `free_trans` and
/// `free_rot` are 0/1 masks gating each DOF (default all free).
ImmersedBody parse_surface(const YAML::Node& s, SimulationConfig& c, Real min_dx) {
    ImmersedBody b{};
    b.cond = -1;
    const std::string type =
        s["type"] ? s["type"].as<std::string>() : "";
    const auto cen = vec3r(s["center"], {0, 0, 0});
    for (int i = 0; i < 3; ++i) b.center[i] = static_cast<float>(cen[i]);
    b.quat[0] = 1.f;
    b.quat[1] = b.quat[2] = b.quat[3] = 0.f;
    b.T     = static_cast<float>(get<Real>(s, "T", 300.0));
    b.alpha = static_cast<float>(get<Real>(s, "alpha", 1.0));
    const auto v = vec3r(s["vel"], {0, 0, 0});
    for (int i = 0; i < 3; ++i) b.vel[i] = static_cast<float>(v[i]);
    const auto w = vec3r(s["omega"], {0, 0, 0});
    for (int i = 0; i < 3; ++i) b.omega[i] = static_cast<float>(w[i]);
    if (b.alpha < 0.f || b.alpha > 1.f)
        throw std::runtime_error("surfaces: alpha must be in [0,1]");
    // contact parameters for round-body collisions (sphere/circle)
    b.rest = static_cast<float>(get<Real>(s, "restitution", 0.9));
    b.mu   = static_cast<float>(get<Real>(s, "friction",    0.3));
    if (b.rest < 0.f || b.rest > 1.f || b.mu < 0.f || b.mu > 1.f)
        throw std::runtime_error(
            "surfaces: restitution/friction must be in [0,1]");

    Real pax[3] = {0, 0, 0};        // principal axes (INF = extruded)
    auto set_axes = [&](Real a0, Real a1, Real a2) {
        const Real ax[3] = {a0, a1, a2};
        for (int i = 0; i < 3; ++i) {
            pax[i] = ax[i];
            b.inv_axes2[i] = std::isfinite(ax[i]) && ax[i] > 0.0
                ? static_cast<float>(1.0 / (ax[i] * ax[i])) : 0.f;
        }
        b.max_axis = 0.f;
        for (Real a : ax)
            if (std::isfinite(a)) b.max_axis =
                std::max(b.max_axis, static_cast<float>(a));
    };

    if (type == "sphere" || type == "circle") {
        const Real r = get<Real>(s, "radius", -1.0);
        if (r <= 0.0)
            throw std::runtime_error("surfaces: sphere/circle needs radius>0");
        b.shape = static_cast<std::uint8_t>(
            type == "sphere" ? SurfaceShape::Sphere : SurfaceShape::Circle);
        set_axes(r, r, type == "circle" ? INFINITY : r);
    } else if (type == "ellipsoid" || type == "ellipse") {
        const YAML::Node& ax = s["axes"];
        if (!ax || ax.size() < 2)
            throw std::runtime_error("surfaces: ellipsoid/ellipse needs axes");
        const Real a0 = ax[0].as<Real>(), a1 = ax[1].as<Real>();
        const Real a2 = type == "ellipse"
            ? INFINITY
            : (ax.size() > 2 ? ax[2].as<Real>() : a0);
        if (a0 <= 0 || a1 <= 0 || (type == "ellipsoid" && a2 <= 0))
            throw std::runtime_error("surfaces: axes must be > 0");
        b.shape = static_cast<std::uint8_t>(
            type == "ellipsoid" ? SurfaceShape::Ellipsoid : SurfaceShape::Ellipse);
        set_axes(a0, a1, a2);
        // orientation: quaternion for 3-D, planar `angle` (deg) for ellipse
        if (const auto q = s["quaternion"]) {
            for (int i = 0; i < 4 && i < static_cast<int>(q.size()); ++i)
                b.quat[i] = q[i].as<float>();
            const float n = std::sqrt(b.quat[0]*b.quat[0] +
                b.quat[1]*b.quat[1] + b.quat[2]*b.quat[2] +
                b.quat[3]*b.quat[3]);
            if (n <= 0.f)
                throw std::runtime_error("surfaces: zero quaternion");
            for (int i = 0; i < 4; ++i) b.quat[i] /= n;
        } else if (s["angle"]) {            // rotation about z (degrees)
            const float th = get<Real>(s, "angle", 0.0) *
                             0.017453292519943295f;
            b.quat[0] = std::cos(0.5f * th);
            b.quat[3] = std::sin(0.5f * th);
        }
    } else if (type == "stl") {
        const std::string file =
            s["file"] ? s["file"].as<std::string>() : "";
        if (file.empty())
            throw std::runtime_error("surfaces: stl needs 'file'");
        const float scale =
            static_cast<float>(get<Real>(s, "scale", 1.0));
        const float sdx =
            static_cast<float>(get<Real>(s, "sdf_dx", 0.5 * min_dx));
        c.stl.push_back(surf::build_sdf(surf::load_stl(file, scale), sdx));
        const surf::TriangulatedSurface& m = c.stl.back();
        b.shape = static_cast<std::uint8_t>(SurfaceShape::Stl);
        b.mesh  = static_cast<std::uint8_t>(c.stl.size() - 1);
        b.max_axis = m.max_axis;
        b.ntris = m.ntris;
        for (int i = 0; i < 3; ++i) {
            b.sdf_n[i]  = m.n[i];
            b.sdf_lo[i] = m.lo[i];
        }
        b.sdf_dx = m.dx;
        if (const auto q = s["quaternion"]) {   // same convention as quadrics
            for (int i = 0; i < 4 && i < static_cast<int>(q.size()); ++i)
                b.quat[i] = q[i].as<float>();
            const float nq = std::sqrt(b.quat[0]*b.quat[0] +
                b.quat[1]*b.quat[1] + b.quat[2]*b.quat[2] + b.quat[3]*b.quat[3]);
            if (nq <= 0.f)
                throw std::runtime_error("surfaces: zero quaternion");
            for (int i = 0; i < 4; ++i) b.quat[i] /= nq;
        } else if (s["angle"]) {
            const float th = get<Real>(s, "angle", 0.0) *
                             0.017453292519943295f;
            b.quat[0] = std::cos(0.5f * th);
            b.quat[3] = std::sin(0.5f * th);
        }
    } else {
        throw std::runtime_error("surfaces: unknown type '" + type +
                                 "' (sphere|ellipsoid|circle|ellipse|stl)");
    }

    // ---- free rigid-body dynamics (two-way gas coupling) ----
    b.mass = static_cast<float>(get<Real>(s, "mass", 0.0));
    if (b.mass < 0.f)
        throw std::runtime_error("surfaces: mass must be >= 0");
    if (b.mass > 0.f) {
        const double m = b.mass;
        if (const auto I = s["inertia"]) {
            if (I.IsSequence()) {
                for (int i = 0; i < 3; ++i)
                    b.inertia[i] = i < static_cast<int>(I.size())
                        ? I[i].as<float>() : 0.f;
            } else {
                const float Is = I.as<float>();
                for (int i = 0; i < 3; ++i) b.inertia[i] = Is;
            }
        } else {   // uniform-solid defaults in principal axes
            if (type == "stl")
                throw std::runtime_error(
                    "surfaces: free stl body needs an explicit 'inertia' "
                    "(no analytic default for arbitrary meshes)");
            const Real a = pax[0], c = pax[1];
            if (type == "sphere") {
                const float I0 = static_cast<float>(0.4 * m * a * a);
                b.inertia[0] = b.inertia[1] = b.inertia[2] = I0;
            } else if (type == "ellipsoid") {
                const Real d = pax[2];
                b.inertia[0] = static_cast<float>(m*(c*c + d*d)/5.0);
                b.inertia[1] = static_cast<float>(m*(a*a + d*d)/5.0);
                b.inertia[2] = static_cast<float>(m*(a*a + c*c)/5.0);
            } else if (type == "circle") {
                const float I0 = static_cast<float>(0.5 * m * a * a);
                b.inertia[0] = b.inertia[1] = b.inertia[2] = I0;
            } else {          // ellipse: m(a^2+b^2)/4 about any axis
                const float I0 = static_cast<float>(0.25*m*(a*a + c*c));
                b.inertia[0] = b.inertia[1] = b.inertia[2] = I0;
            }
        }
        const bool planar_2d = (type == "circle" || type == "ellipse");
        auto mask = [&](const char* key, const math::Vector<Real,3>& def, float out[3]) {
            const auto mm = vec3r(s[key], def);
            for (int i = 0; i < 3; ++i)
                out[i] = mm[i] != 0.0 ? 1.f : 0.f;
        };
        mask("free_trans", planar_2d ? math::Vector<Real,3>{1, 1, 0}
                                     : math::Vector<Real,3>{1, 1, 1}, b.free_t);
        mask("free_rot",   planar_2d ? math::Vector<Real,3>{0, 0, 1}
                                     : math::Vector<Real,3>{1, 1, 1}, b.free_r);
        for (int i = 0; i < 3; ++i)
            if (b.free_r[i] > 0.f && b.inertia[i] <= 0.f)
                throw std::runtime_error(
                    "surfaces: free rotation on axis " +
                    std::to_string(i) + " needs inertia > 0");
    }

    // ---- internal conduction (body-fitted Gmsh tet mesh) --------------
    // cond_mesh: path to an ASCII .msh (v2.2/v4) filling the solid with
    // tets + boundary tris, coordinates in the body-local frame relative
    // to `center`.  Enables the nodal temperature field: hits deposit
    // energy onto boundary-face nodes and re-emit at the local T_s.
    if (const auto cm = s["cond_mesh"]) {
        const std::string file = cm.as<std::string>();
        const double kap = get<Real>(s, "kappa", -1.0);
        const double rho = get<Real>(s, "rho",   -1.0);
        const double cp  = get<Real>(s, "cp",    -1.0);
        if (kap <= 0.0 || rho <= 0.0 || cp <= 0.0)
            throw std::runtime_error(
                "surfaces: cond_mesh needs kappa/rho/cp > 0");
        const double fdx = get<Real>(s, "cond_vox_dx", 0.0);
        c.cond.push_back(surf::load_cond_gmsh(file));
        // 2-D planar meshes conduct per unit depth; scale by the solid's
        // physical extrusion length so deposits stay in real joules.
        // Default: the domain's z extent (the slab a z-extruded circle/
        // ellipse actually represents in the gas).
        c.cond.back().extrude = get<Real>(
            s, "cond_extrude", c.hi[2] - c.lo[2]);
        surf::assemble_cond(c.cond.back(), kap, rho, cp, fdx);
        b.cond = static_cast<std::int8_t>(c.cond.size() - 1);
    }
    return b;
}

} // namespace

std::expected<SimulationConfig, std::string> SimulationConfig::load(const std::string& path) {
    SimulationConfig c;
    try {
        const YAML::Node root = YAML::LoadFile(path);

        c.axisymmetric = get<bool>(root, "axisymmetric", false);
        c.radial_weight = c.axisymmetric && get<bool>(root, "radial_weight", true);
        // ---- domain ----
        if (const auto d = root["domain"]) {
            c.lo  = vec3r(d["lo"], c.lo);
            c.hi  = vec3r(d["hi"], c.hi);
            for (int i = 0; i < 3; ++i)
                if (d["cells"] && i < static_cast<int>(d["cells"].size()))
                    c.cells[i] = d["cells"][i].as<Index>();
        }
        for (int i = 0; i < 3; ++i)
            if (!(c.hi[i] > c.lo[i]) || c.cells[i] <= 0)
                return std::unexpected("domain: need hi > lo and cells > 0");

        if (c.axisymmetric) {
            if (c.cells[2] != 1 || c.lo[1] != 0.)
                return std::unexpected("axisymmetric requires nz == 1 and y_min == 0");
            if (c.lo[2] > 0 || c.hi[2] <= 0)
                return std::unexpected("axisymmetric dummy z interval must contain 0");
            for (auto& p : c.axis.port) p.hi = c.hi[1];
        }

        // ---- gas ----
        const bool clustering = cluster_enabled(root["cluster"]);
        GasMixture& gas = c.gas;
        gas.n = 0;
        std::vector<Real> frac;
        std::vector<std::string> names;
        if (const auto g = root["gas"]) {
            const YAML::Node sp = g["species"];
            if (sp && sp.IsSequence()) {
                for (const auto& item : sp) {
                    if (gas.n >= maxSpeciesCount)
                        return std::unexpected("too many species (max 8)");
                    std::string nm;
                    gas.sp[gas.n] = parse_species(item, nm, clustering);
                    names.push_back(nm);
                    frac.push_back(get<Real>(item, "frac", 1.0));
                    ++gas.n;
                }
            } else if (sp && sp.IsMap()) {
                std::string nm;
                gas.sp[0] = parse_species(sp, nm, clustering);
                names.push_back(nm);
                frac.push_back(1.0);
                gas.n = 1;
            }
            c.fn = get<Real>(g, "fn", c.fn);
            c.t0 = get<Real>(g, "t0", c.t0);
            c.n0 = get<Real>(g, "n0", c.n0);
            c.v0 = vec3(g["v0"], c.v0);
            c.ic = get<std::string>(g, "ic", c.ic);
            c.ic_u0 = get<Real>(g, "ic_u0", c.ic_u0);
            if (c.ic != "uniform" && c.ic != "tgv" &&
                !(c.axisymmetric && (c.ic == "vacuum" || c.ic == "reservoir")))
                throw std::runtime_error("gas.ic must be uniform, tgv, or axisymmetric vacuum/reservoir");
            if (c.ic == "tgv" && c.ic_u0 <= 0.0)
                throw std::runtime_error("gas: ic tgv needs ic_u0 > 0");
        }
        if (frac.empty()) {           // gas absent -> single preset N2
            gas.sp[0] = preset::N2;
            names.push_back("N2");
            frac.push_back(1.0);
            gas.n = 1;
        }
        if (const auto node = root["cluster"]) {
            auto& m = c.cluster;
            const bool explicit_gas = root["gas"] && root["gas"]["species"];
            if (!explicit_gas) names[0] = "Ar";
            parse_cluster(node, c, names);
            if (m.on) {
                const int a = m.condensable_species;
                auto& sp = gas.sp[a];
                if (!explicit_gas) sp = preset::Ar;
                if (sp.zeta_rot || sp.zeta_vib)
                    return std::unexpected("cluster requires a monatomic condensable species");
                if (explicit_gas) {
                    const auto seq = root["gas"]["species"];
                    const auto item = seq.IsSequence() ? seq[a] : seq;
                    // Retain the higher-precision legacy pure Ar preset unless
                    // the species is explicitly selected or its mass supplied.
                    if (!node["m1"] && (gas.n > 1 || node["condensable_species"] ||
                        item["mass"] || names[a] != "Ar")) m.m1 = sp.mass;
                    if (!node["d_ref"]) m.d_ref = sp.d_ref;
                    if (!node["T_ref"]) m.T_ref = sp.t_ref;
                    if (!node["omega"]) m.omega = sp.omega;
                }
                sp.mass = m.m1; sp.d_ref = m.d_ref;
                sp.t_ref = m.T_ref; sp.omega = m.omega;
                for (int k = 0; k < gas.n; ++k) {
                    const auto& p = gas.sp[k];
                    if (!(p.mass > 0 && p.d_ref > 0 && p.t_ref > 0 && p.omega >= .5 &&
                          p.omega <= 1 && p.zeta_rot >= 0 && p.zeta_vib >= 0 &&
                          p.z_rot >= 0 && p.z_vib >= 0 && frac[k] >= 0 &&
                          std::isfinite(p.mass + p.d_ref + p.t_ref + p.zeta_rot +
                                        p.zeta_vib + p.z_rot + p.z_vib + frac[k])))
                        return std::unexpected("cluster: invalid gas parameters");
                }
            }
        }
        // normalise fractions into a cdf + mixture means
        {
            Real sum = 0;
            for (Real f : frac) sum += f;
            if (sum <= 0) return std::unexpected("gas: fractions sum to 0");
            Real acc = 0;
            gas.mass_avg = gas.zeta_rot_avg = gas.zeta_vib_avg = 0;
            for (std::uint8_t i = 0; i < gas.n; ++i) {
                acc += frac[i] / sum;
                gas.cdf[i] = acc;
                const Real w = frac[i] / sum;
                gas.mass_avg     += w * gas.sp[i].mass;
                gas.zeta_rot_avg += w * gas.sp[i].zeta_rot;
                gas.zeta_vib_avg += w * gas.sp[i].zeta_vib;
            }
            gas.cdf[gas.n - 1] = 1.0;   // exact guard
        }

        // ---- boundaries ----
        for (std::size_t f = 0; f < 6; ++f) c.bc_kind[f] = BoundaryKind::WallDiffuse;
        if (c.axisymmetric) c.bc_kind[4] = c.bc_kind[5] = BoundaryKind::Periodic;
        auto wall_kind = [](const YAML::Node& node, const char* key, const char* fallback) {
            auto kind = parse_kind(get<std::string>(node, key, fallback));
            if (kind != BoundaryKind::WallSpecular && kind != BoundaryKind::WallDiffuse)
                throw std::runtime_error("axisymmetric wall must be specular or diffuse");
            return kind;
        };
        if (const auto b = root["boundaries"]) {
            for (std::size_t f = 0; f < 6; ++f) {
                const auto fb = b[kFaceNames[f]];
                if (!fb) continue;
                auto type = fb["type"].as<std::string>();
                c.bc_kind[f] = (c.axisymmetric && f == 2 && type == "axis")
                              ? BoundaryKind::WallSpecular : parse_kind(type);
                if (fb["inlet_r_min"] || fb["inlet_r_max"] || fb["outside"]) {
                    if (!c.axisymmetric || f > 1 || c.bc_kind[f] != BoundaryKind::Inlet)
                        return std::unexpected("inlet radius mask requires an axisymmetric x inlet");
                    auto& p = c.axis.port[f];
                    p.lo = get<double>(fb, "inlet_r_min", 0.);
                    p.hi = get<double>(fb, "inlet_r_max", c.hi[1]);
                    p.T = get<double>(fb, "T_wall", 300.);
                    p.wall = wall_kind(fb, "outside", "specular");
                    if (!(p.lo >= 0 && p.lo < p.hi && p.hi <= c.hi[1] && p.T > 0))
                        return std::unexpected("invalid inlet radial interval or T_wall");
                }
                c.bc[f].T     = get<Real>(fb, "T", c.bc[f].T);
                c.bc[f].vel   = vec3(fb["vel"], c.bc[f].vel);
                c.bc[f].n_in  = get<Real>(fb, "n_in", c.bc[f].n_in);
                c.bc[f].alpha = get<Real>(fb, "alpha", c.bc[f].alpha);
            }
        }
        // sanity: an axis is periodic only when BOTH faces are
        for (int d = 0; d < 3; ++d) {
            const bool pl = c.bc_kind[2*d]   == BoundaryKind::Periodic;
            const bool pr = c.bc_kind[2*d+1] == BoundaryKind::Periodic;
            if (pl != pr)
                return std::unexpected(
                    "boundaries: periodic needs both faces of an axis");
        }

        if (const auto node = root["nozzle"]) {
            if (!c.axisymmetric || c.bc_kind[0] == BoundaryKind::Periodic)
                return std::unexpected("nozzle requires axisymmetric nonperiodic x");
            auto& n = c.axis.nozzle;
            n.start = get<double>(node, "x_start", c.lo[0]);
            n.end = node["x_end"].as<double>();
            n.radius = node["r_in"].as<double>();
            double exit = node["r_out"].as<double>();
            n.wall = wall_kind(node, "wall", "diffuse");
            n.T = get<double>(node, "T_wall", 300.);
            if (!(n.start >= c.lo[0] && n.end > n.start && n.end <= c.hi[0] &&
                  ((n.radius > 0 && exit > 0) || (n.radius == 0 && exit == 0)) &&
                  n.radius <= c.hi[1] && exit <= c.hi[1] && n.T > 0))
                return std::unexpected("invalid nozzle dimensions or T_wall");
            n.slope = (exit - n.radius) / (n.end - n.start);
            if (n.start == c.lo[0]) c.axis.port[0].hi = std::min(n.radius, c.axis.port[0].hi);
            if (n.end == c.hi[0]) c.axis.port[1].hi = std::min(exit, c.axis.port[1].hi);
            for (int f = 0; f < 2; ++f)
                if (c.bc_kind[f] == BoundaryKind::Inlet && c.axis.port[f].lo >= c.axis.port[f].hi)
                    return std::unexpected("nozzle blocks inlet");
        }

        if (const auto node = root["reservoir"]) {
            const auto& n = c.axis.nozzle;
            if (!node.IsMap() || !c.axis.interior(c.lo[0]))
                return std::unexpected("reservoir requires a nozzle with x_start > x_min");
            const double h = node["h"].as<double>();
            if (!(h > 0 && h >= n.radius && h <= c.hi[1] && c.n0 > 0))
                return std::unexpected("reservoir requires n0 > 0, 0 < h <= y_max and r_in <= h");
            // The axial and cylindrical ports share a single stagnation state.
            if (root["boundaries"] && root["boundaries"]["x-"]) {
                const auto face = root["boundaries"]["x-"];
                const auto& b = c.bc[0];
                if (c.bc_kind[0] != BoundaryKind::Inlet || b.vel.normSquared() ||
                    (face["T"] && b.T != c.t0) || (face["n_in"] && b.n_in != c.n0) ||
                    c.axis.port[0].lo || (face["inlet_r_max"] && c.axis.port[0].hi != h))
                    return std::unexpected("reservoir sets x- to a stagnant inlet at "
                                           "gas.n0, gas.t0 and radius h");
            }
            c.axis.port[0].stagnation = true;
            c.axis.port[0].hi = h;
            c.bc_kind[0] = BoundaryKind::Inlet;
            c.bc[0] = {.T = c.t0, .vel = {}, .n_in = c.n0};
        } else if (c.ic == "reservoir") {
            return std::unexpected("gas.ic: reservoir requires reservoir.h");
        }

        // ---- immersed analytic surfaces ----
        c.surf.n = 0;
        if (const auto sf = root["surfaces"]) {
            if (!sf.IsSequence())
                return std::unexpected("surfaces: expected a sequence");
            for (const auto& item : sf) {
                if (c.surf.n >= kMaxBodies)
                    return std::unexpected("surfaces: too many bodies (max "
                                           + std::to_string(kMaxBodies) + ")");
                const Real min_dx = std::min({
                    (c.hi[0]-c.lo[0]) / c.cells[0],
                    (c.hi[1]-c.lo[1]) / c.cells[1],
                    (c.hi[2]-c.lo[2]) / c.cells[2]});
                c.surf.body[c.surf.n] = parse_surface(item, c, min_dx);
                ++c.surf.n;
            }
        }

        // ---- run ----
        if (const auto r = root["run"]) {
            c.collision_subcells = get<bool>(r, "collision_subcells", false);
            c.steps         = get<int>(r, "steps", c.steps);
            c.dt            = get<Real>(r, "dt", c.dt);
            c.ppc           = get<int>(r, "ppc", c.ppc);
            c.sample_every  = get<int>(r, "sample_every", c.sample_every);
            c.diag_every    = get<int>(r, "diag_every", c.diag_every);
            c.output_every  = get<int>(r, "output_every", c.output_every);
            c.max_particles = get<Index>(r, "max_particles", c.max_particles);
            c.seed          = get<std::uint64_t>(r, "seed", c.seed);
            c.collision_model = get<std::string>(r, "collision_model",
                                                 c.collision_model);
            c.exchange        = get<std::string>(r, "exchange", c.exchange);
            c.output_prefix   = get<std::string>(r, "output_prefix",
                                                 c.output_prefix);
            c.cond_every      = get<int>(r, "cond_every", c.cond_every);
            c.cond_out_every  = get<int>(r, "cond_out_every",
                                         c.cond_out_every);
        }
        if (c.collision_model != "vss" && c.collision_model != "vhs")
            return std::unexpected("run.collision_model must be vss|vhs");
        if (c.exchange != "auto" && c.exchange != "nccl" &&
            c.exchange != "mpi")
            return std::unexpected("run.exchange must be auto|nccl|mpi");

        // ---- point-particle coupling (SPARTA fix point/particle port) --
        // point_particles:
        //   file: pp.txt            # id type x y z vx vy vz d T rho cp
        //   every: 10               # coupling cadence [steps]
        //   feedback: true          # apply Eq.(14)-(21) onto the gas
        //   drag: singh|table       # Singh 2022 correlation or Cd(s) file
        //   drag_table: cd.tbl
        //   fnum_s: 1.0             # real grains per point particle
        //   gravity: [0,0,0]
        //   smooth: 10              # EMA window on the sampled cell state
        //   sigma: 1.0              # thermal accommodation
        //   surf: true              # specular bounce off immersed bodies
        //   surf_e: 1.0
        //   traj: output/pp.csv     # trajectory dump (rank 0)
        //   traj_every: 100
        if (const auto ppn = root["point_particles"]) {
            if (!ppn.IsMap())
                return std::unexpected(
                    "point_particles: expected a map");
            auto& P = c.pp;
            P.on         = true;
            P.file       = get<std::string>(ppn, "file", "");
            P.every      = get<int>(ppn, "every", 1);
            P.feedback   = get<bool>(ppn, "feedback", true);
            P.fnum_s     = get<double>(ppn, "fnum_s", 1.0);
            P.smooth     = get<int>(ppn, "smooth", 1);
            P.sigma      = get<double>(ppn, "sigma", 1.0);
            P.surf       = get<bool>(ppn, "surf", true);
            P.surf_e     = get<double>(ppn, "surf_e", 1.0);
            P.max_pp     = get<Index>(ppn, "max_pp", 65536);
            P.traj       = get<std::string>(ppn, "traj", "");
            P.traj_every = get<int>(ppn, "traj_every", 0);
            P.h5_prefix  = get<std::string>(ppn, "h5_prefix", "");
            P.h5_every   = get<int>(ppn, "h5_every", 0);
            P.temperature = get<bool>(ppn, "temperature", false);
            if (const auto ht = ppn["heat"]) {
                const std::string hm = ht.as<std::string>();
                if (hm == "gss")        { P.heat = 1; P.temperature = true; }
                else if (hm == "table") { P.heat = 0; P.temperature = true; }
                else if (hm == "off")   { P.temperature = false; }
                else return std::unexpected(
                    "point_particles.heat must be gss|table|off");
            }
            P.heat_table = get<std::string>(ppn, "heat_table", "");
            P.dem        = get<bool>(ppn, "dem", false);
            P.kn         = get<double>(ppn, "kn", 0.0);
            P.kt         = get<double>(ppn, "kt", 0.0);
            P.gn         = get<double>(ppn, "gn", 0.0);
            P.gt         = get<double>(ppn, "gt", 0.0);
            P.mu         = get<double>(ppn, "mu", 0.0);
            if (P.kn > 0.0) P.dem = true;
            if (const auto dr = ppn["drag"]) {
                const std::string dm = dr.as<std::string>();
                if (dm == "singh")      P.drag = 1;
                else if (dm == "table") P.drag = 0;
                else return std::unexpected(
                    "point_particles.drag must be singh|table");
            }
            P.drag_table = get<std::string>(ppn, "drag_table", "");
            if (const auto g3 = ppn["gravity"]) {
                if (!g3.IsSequence() || g3.size() != 3)
                    return std::unexpected(
                        "point_particles.gravity must be [x,y,z]");
                for (int i = 0; i < 3; ++i)
                    P.gravity[i] = g3[i].as<double>();
            }
            if (P.file.empty())
                return std::unexpected("point_particles: needs 'file'");
            if (P.every <= 0)
                return std::unexpected("point_particles.every must be >0");
            if (P.fnum_s <= 0)
                return std::unexpected("point_particles.fnum_s must be >0");
            if (P.drag == 0 && P.drag_table.empty())
                return std::unexpected(
                    "point_particles: drag table needs 'drag_table'");
            if (P.temperature && P.heat == 0 && P.heat_table.empty())
                return std::unexpected(
                    "point_particles: heat table needs 'heat_table'");
            if (P.dem && P.kn <= 0.0)
                return std::unexpected(
                    "point_particles: dem requires kn > 0");
            if (P.kt < 0.0 || P.gn < 0.0 || P.gt < 0.0 || P.mu < 0.0)
                return std::unexpected(
                    "point_particles: kt/gn/gt/mu must be >= 0");
            if (P.sigma <= 0 || P.sigma > 1)
                return std::unexpected(
                    "point_particles.sigma must be in (0,1]");
            if (P.surf_e < 0 || P.surf_e > 1)
                return std::unexpected(
                    "point_particles.surf_e must be in [0,1]");
            if (P.smooth < 1)
                return std::unexpected("point_particles.smooth must be >=1");
        }

        // ---- isothermal bath -------------------------------------------
        // thermostat:
        //   T0: 300            # target temperature [K] (default gas.t0)
        //   type: rescale      # rescale | berendsen
        //   tau: 1e-7          # berendsen relaxation time [s]
        //   every: 10          # application cadence [steps]
        if (const auto tn = root["thermostat"]) {
            if (!tn.IsMap())
                return std::unexpected("thermostat: expected a map");
            auto& T = c.th;
            T.on    = true;
            T.T0    = get<Real>(tn, "T0", static_cast<Real>(-1));
            T.tau   = get<Real>(tn, "tau", static_cast<Real>(0));
            T.every = get<int>(tn, "every", 10);
            if (const auto ty = tn["type"]) {
                const std::string s = ty.as<std::string>();
                if (s == "rescale")        T.type = 0;
                else if (s == "berendsen") T.type = 1;
                else return std::unexpected(
                    "thermostat.type must be rescale|berendsen");
            }
            if (T.every <= 0)
                return std::unexpected("thermostat.every must be >0");
            if (T.type == 1 && T.tau <= 0)
                return std::unexpected(
                    "thermostat.tau must be >0 for berendsen");
            if (T.T0 <= 0) T.T0 = c.t0;
        }

        // ---- physical-space velocity forcing ---------------------------
        // forcing:
        //   nmodes: 64          # cap on modes drawn from the band
        //   kmin: 1.0           # |k| shell, multiples of 2*pi/L_min
        //   kmax: 2.0
        //   chi: 0.0            # dilatational fraction in [0,1]
        //   eps: 1e8            # injection per unit mass [m^2/s^3]
        //   tau: 4e-5           # phase correlation time [s], 0=static
        //   amax: 0             # optional |A| cap [m/s^2]
        //   every: 1            # kick cadence [steps]
        //   seed: 0             # wave-table seed (0 -> run.seed)
        if (const auto fn = root["forcing"]) {
            if (!fn.IsMap())
                return std::unexpected("forcing: expected a map");
            auto& F = c.fc;
            F.on     = true;
            F.nmodes = get<int>(fn, "nmodes", 64);
            F.kmin   = get<double>(fn, "kmin", 1.0);
            F.kmax   = get<double>(fn, "kmax", 2.0);
            F.chi    = get<double>(fn, "chi", 0.0);
            F.eps    = get<double>(fn, "eps", 0.0);
            F.tau    = get<double>(fn, "tau", 0.0);
            F.amax   = get<double>(fn, "amax", 0.0);
            F.every  = get<int>(fn, "every", 1);
            F.seed   = get<std::uint64_t>(fn, "seed", 0);
            F.ramp   = get<int>(fn, "ramp", 0);
            F.stripes= get<int>(fn, "stripes", 0);
            if (const auto w = fn["window"]) {
                if (!w.IsSequence() || w.size() != 2)
                    return std::unexpected(
                        "forcing.window must be [t0,t1]");
                F.t0 = w[0].as<long>();
                F.t1 = w[1].as<long>();
            }
            if (F.t1 >= 0 && F.t1 <= F.t0)
                return std::unexpected(
                    "forcing.window needs t1 > t0 (or t1 = -1)");
            if (F.ramp < 0)
                return std::unexpected("forcing.ramp must be >=0");
            if (F.stripes < 0)
                return std::unexpected("forcing.stripes must be >=0");
            if (F.kmin <= 0 || F.kmax <= F.kmin)
                return std::unexpected(
                    "forcing: needs 0 < kmin < kmax");
            if (F.chi < 0 || F.chi > 1)
                return std::unexpected("forcing.chi must be in [0,1]");
            if (F.eps <= 0)
                return std::unexpected("forcing.eps must be >0");
            if (F.tau < 0)
                return std::unexpected("forcing.tau must be >=0");
            if (F.every <= 0)
                return std::unexpected("forcing.every must be >0");
            if (F.nmodes <= 0)
                return std::unexpected("forcing.nmodes must be >0");
        }

        // ---- uniform body force ----------------------------------------
        // body_force:
        //   g: [5e5, 0, 0]      # acceleration [m/s^2]
        //   every: 1            # kick cadence [steps]
        if (const auto bn = root["body_force"]) {
            if (!bn.IsMap())
                return std::unexpected("body_force: expected a map");
            auto& B = c.bf;
            B.on    = true;
            B.every = get<int>(bn, "every", 1);
            if (const auto g3 = bn["g"]) {
                if (!g3.IsSequence() || g3.size() != 3)
                    return std::unexpected(
                        "body_force.g must be [x,y,z]");
                for (int i = 0; i < 3; ++i)
                    B.g[i] = g3[i].as<double>();
            }
            if (B.every <= 0)
                return std::unexpected(
                    "body_force.every must be >0");
        }

        // ---- GPU-native octree/quadtree AMR ----------------------------
        // amr:
        //   max_level: 2        # max depth (1 .. 6)
        //   max_cells: 0        # Arena leaf cap (0 -> auto)
        //   every: 200          # dynamic adapt cadence [steps] (0 = static)
        //   surf_level: 2       # target level near immersed surfaces
        //   surf_band: 1.5      # distance band in units of root dx
        //   kn_split: 1.0       # refine when dx / lambda_mfp > kn_split
        //   kn_merge: 0.3       # coarsen when dx / lambda_mfp < kn_merge
        //   min_ppc: 8          # min particles per child cell after split
        //   boxes:
        //     - {lo: [x0,y0,z0], hi: [x1,y1,z1], level: 2}
        if (const auto an = root["amr"]) {
            if (!an.IsMap())
                return std::unexpected("amr: expected a map");
            auto& A = c.amr;
            A.on         = true;
            A.max_level  = get<int>(an, "max_level", 2);
            A.max_cells  = get<Index>(an, "max_cells", 0);
            A.every      = get<int>(an, "every", 0);
            A.surf_level = get<int>(an, "surf_level", 0);
            A.surf_band  = get<double>(an, "surf_band", 1.5);
            A.kn_split   = get<double>(an, "kn_split", 0.0);
            A.kn_merge   = get<double>(an, "kn_merge", 0.0);
            A.min_ppc    = get<int>(an, "min_ppc", 8);
            if (A.max_level < 1 || A.max_level > static_cast<int>(kMaxAmrLevel))
                return std::unexpected("amr.max_level must be in [1,6]");
            if (A.every < 0)
                return std::unexpected("amr.every must be >= 0");
            if (A.surf_level < 0 || A.surf_level > A.max_level)
                return std::unexpected("amr.surf_level must be in [0,max_level]");
            if (A.kn_split < 0 || A.kn_merge < 0)
                return std::unexpected("amr.kn_split/kn_merge must be >= 0");
            if (const auto bx = an["boxes"]) {
                if (!bx.IsSequence())
                    return std::unexpected("amr.boxes: expected a sequence");
                for (const auto& item : bx) {
                    if (A.n_boxes >= static_cast<int>(kMaxAmrBoxes))
                        return std::unexpected("amr.boxes: too many boxes");
                    const auto blo = vec3r(item["lo"], {0, 0, 0});
                    const auto bhi = vec3r(item["hi"], {0, 0, 0});
                    RefinementRegion b{};
                    for (int d = 0; d < 3; ++d) {
                        b.lo[d] = static_cast<float>(blo[d]);
                        b.hi[d] = static_cast<float>(bhi[d]);
                    }
                    b.level = std::clamp(get<int>(item, "level", A.max_level),
                                         0, A.max_level);
                    A.boxes[A.n_boxes++] = b;
                }
            }
        }

        // ---- dynamic MPI load balancing -----------------------------------
        // balance:
        //   every: 500          # repartition cadence [steps]
        //   thresh: 1.25        # trigger when rank w_max/w_mean > thresh
        //   grow: 1.5           # per-axis block growth cap (buffer sizing)
        //   leaf_w: 4.0         # per-cell overhead weight [particle units]
        if (const auto bn = root["balance"]) {
            if (!bn.IsMap())
                return std::unexpected("balance: expected a map");
            auto& B = c.bal;
            B.on     = true;
            B.every  = get<int>(bn, "every", 0);
            B.thresh = get<double>(bn, "thresh", 1.25);
            B.grow   = get<double>(bn, "grow", 1.5);
            B.leaf_w = get<double>(bn, "leaf_w", 4.0);
            if (B.every <= 0)
                return std::unexpected("balance.every must be >0");
            if (B.thresh < 1.0)
                return std::unexpected("balance.thresh must be >=1");
            if (B.grow < 1.0)
                return std::unexpected("balance.grow must be >=1");
            if (B.leaf_w < 0.0)
                return std::unexpected("balance.leaf_w must be >=0");
        }
        if (c.collision_subcells && (!c.axisymmetric || c.cluster.on || c.axis.nozzle.active()
            || gas.n != 1 || gas.sp[0].zeta_rot || gas.sp[0].zeta_vib ||
            Count(c.cells[0]) * c.cells[1] > (1<<23)))
            return std::unexpected("run.collision_subcells requires axisymmetric pure monatomic gas "
                                   "without clusters or nozzle and at most 2^23 cells");
        if (c.axisymmetric) {
            if (c.bc_kind[2] != BoundaryKind::WallSpecular)
                return std::unexpected("axisymmetric y- must be axis, symmetry or specular");
            if (!is_wall(c.bc_kind[3]) && c.bc_kind[3] != BoundaryKind::Outlet)
                return std::unexpected("axisymmetric y+ must be a wall or outlet");
            if (c.bc_kind[4] != BoundaryKind::Periodic || c.bc_kind[5] != BoundaryKind::Periodic)
                return std::unexpected("axisymmetric z faces must be omitted or periodic");
            for (int f = 0; f < 4; ++f) {
                const auto& b = c.bc[f];
                if (c.bc_kind[f] == BoundaryKind::Internal ||
                    (is_wall(c.bc_kind[f]) && b.vel[f/2] != 0) ||
                    (c.bc_kind[f] == BoundaryKind::Inlet && !(b.n_in > 0)) ||
                    !(b.T > 0 && b.alpha >= 0 && b.alpha <= 1))
                    return std::unexpected("axisymmetric invalid boundary or moving normal wall");
            }
            if (c.pp.on || c.amr.on || c.fc.on || c.bf.on || c.th.on || c.surf.n || c.ic == "tgv")
                return std::unexpected("axisymmetric excludes point_particles, AMR, forcing, "
                                       "body_force, thermostat, surfaces and TGV. Use nozzle for a bore");
            if (Count(c.cells[0]) * c.cells[1] > std::numeric_limits<Index>::max())
                return std::unexpected("axisymmetric grid exceeds 32-bit cell indices");
        }
        if (c.cluster.on) {
            if (c.pp.on || c.fc.on || c.amr.on)
                return std::unexpected("cluster: point_particles, forcing and amr require separate mass-aware coupling");
        }
        if (c.axisymmetric || c.cluster.on) {
            bool density_ok = c.n0 > 0 || (c.ic == "vacuum" && c.n0 == 0 && c.fn > 0);
            if (!(c.t0>0 && density_ok && c.dt>0 && c.ppc>0 && c.sample_every>0 &&
                  c.output_every>0 && c.diag_every>0 && c.steps>0))
                return std::unexpected("invalid initial or time-stepping parameters");
        }
    } catch (const std::exception& e) {
        return std::unexpected(std::string("config: ") + e.what());
    }
    return c;
}

Real inlet_flux(Real n, Real T, Real m, Real u_n) {
    const Real sigma = std::sqrt(kBoltzmann * T / m);
    const Real s     = u_n / sigma;
    const Real phi   = std::exp(-0.5 * s * s) / std::sqrt(2.0 * M_PI);
    const Real Phi_n = 0.5 * (1.0 + std::erf(s / std::sqrt(2.0)));
    return n * (sigma * phi + u_n * Phi_n);
}

} // namespace dsmc
