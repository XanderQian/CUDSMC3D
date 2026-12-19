// Ring geometry for the x-r mesh. z is a dummy output dimension.
#pragma once
#include "boundaries/DomainBoundaries.hpp"
#include "mesh/CartesianBlock.hpp"
#include <algorithm>

namespace dsmc::axis {
constexpr double pi = 3.14159265358979323846;

struct OrificeGeometry {
    double lo = 0, hi = 0, T = 300;
    BoundaryKind wall = BoundaryKind::WallSpecular;
    bool stagnation = false; // the outer rim also feeds the upstream cylinder
};

// Solid outside a linear bore, with two exposed plane faces.
struct NozzleGeometry {
    double start = 0, end = 0, radius = 0, slope = 0, T = 300;
    BoundaryKind wall = BoundaryKind::WallDiffuse;
    DSMC_HD bool active() const { return end > start; }
    DSMC_HD double at(double x) const { return radius + slope * (x - start); }
};

struct AxisymmetricOptions {
    OrificeGeometry port[2];
    NozzleGeometry nozzle;
    DSMC_HD double reservoir_h() const { return port[0].stagnation ? port[0].hi : 0.; }
    bool interior(double xmin) const { return nozzle.active() && nozzle.start > xmin; }
};

DSMC_HD inline int ring(const CartesianBlock& g, double r) {
    int j = int(floor(r * g.inv_dx[1]));
    return j < 0 ? 0 : j >= g.n_global[1] ? g.n_global[1] - 1 : j;
}
DSMC_HD inline double weight(const CartesianBlock& g, int j, bool weighted) {
    return weighted ? (j + .5) / g.n_global[1] : 1.;
}
DSMC_HD inline double area(double lo, double hi) {
    return pi * (hi - lo) * (hi + lo);
}
DSMC_HD inline double radius(double lo, double hi, double u) {
    return sqrt(lo * lo + u * (hi - lo) * (hi + lo));
}

// V/W for a full cell in weighted mode, mean cell volume otherwise.
inline double reference_volume(const CartesianBlock& g, bool weighted) {
    return pi * g.ghi[1] * g.dx[1] * g.dx[0] * (weighted ? 2 : 1);
}

// Integral of the open ring between two planes *inside* the bore.
// Split the linear radius at both ring crossings, including decreasing cones.
DSMC_HD inline double bore_volume(const NozzleGeometry& nozzle, double lo, double hi, double a,
                                  double end) {
    double ra = nozzle.at(a), rb = nozzle.at(end);
    if (ra > rb) std::swap(ra, rb);
    if (ra >= hi) return (end - a) * area(lo, hi);
    if (rb <= lo) return 0.;
    if (ra == rb) return (end - a) * area(lo, ra);
    double l = std::max(lo, ra), h = std::min(hi, rb);
    double integral = (h - l) * (area(lo, l) + pi * (h - l) * (h + 2 * l) / 3);
    integral += (rb - h) * area(lo, hi);
    return (end - a) * integral / (rb - ra);
}

// Cumulative volume for a ring spanning any number of axial cells.
// Also used for the inverse CDF of a uniform fill through a tapered bore.
struct DomainSections {
    double upstream, bore, downstream;
    DSMC_HD double total() const { return upstream + bore + downstream; }
};
DSMC_HD inline DomainSections sections(const NozzleGeometry& nozzle, double h, double a, double b, double lo,
                                 double hi) {
    DomainSections v{};
    if (a < nozzle.start && (!h || lo < h)) {
        double open = h ? area(lo, std::min(h, hi)) : area(lo, hi);
        v.upstream = (std::min(b, nozzle.start) - a) * open;
    }
    if (b > nozzle.end) v.downstream = (b - std::max(nozzle.end, a)) * area(lo, hi);
    a = std::max(a, nozzle.start);
    b = std::min(b, nozzle.end);
    if (a < b) v.bore = bore_volume(nozzle, lo, hi, a, b);
    return v;
}

inline double volume(const CartesianBlock& g, int c, const NozzleGeometry& nozzle, double h = 0) {
    int j = g.i0[1] + c / g.n_local[0];
    double lo = j * g.dx[1], hi = (j + 1) * g.dx[1];
    int i = g.i0[0] + c % g.n_local[0];
    double a = g.glo[0] + i * g.dx[0], b = g.glo[0] + (i + 1) * g.dx[0];
    if (!nozzle.active() || a >= nozzle.end) return area(lo, hi) * g.dx[0];
    return sections(nozzle, h, a, b, lo, hi).total();
}

// W at the inner trace of r=h, including when h is a mesh face.
DSMC_HD inline int source_ring(const CartesianBlock& g, double h) {
    int j = ring(g, h);
    return j > 0 && h <= j * g.dx[1] ? j - 1 : j;
}
} // namespace dsmc::axis
