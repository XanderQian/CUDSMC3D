// Ring geometry for the x-r mesh. z is a dummy output dimension.
#pragma once
#include "bc/boundary.hpp"
#include "mesh/structured_grid.hpp"
#include <algorithm>

namespace dsmc::axis {
constexpr double pi = 3.14159265358979323846;

struct Orifice {
    double lo = 0, hi = 0, T = 300;
    BCKind wall = BCKind::WallSpecular;
};

// Solid outside a straight bore running from the left boundary to end.
// A particle can also strike the back of the lip at x=end.
struct Nozzle {
    double start = 0, end = 0, radius = 0, slope = 0, T = 300;
    BCKind wall = BCKind::WallDiffuse;
    DSMC_HD bool active() const { return end > start; }
    DSMC_HD double at(double x) const { return radius + slope * (x - start); }
};

struct Options {
    Orifice port[2];
    Nozzle nozzle;
};

DSMC_HD inline int ring(const Grid& g, double r) {
    int j = int(floor(r * g.inv_dx[1]));
    return j < 0 ? 0 : j >= g.n_global[1] ? g.n_global[1] - 1 : j;
}
DSMC_HD inline double weight(const Grid& g, int j, bool weighted) {
    return weighted ? (j + .5) / g.n_global[1] : 1.;
}
DSMC_HD inline double area(double lo, double hi) { return pi * (hi - lo) * (hi + lo); }
DSMC_HD inline double radius(double lo, double hi, double u) {
    return sqrt(lo * lo + u * (hi - lo) * (hi + lo));
}

// V/W for a full cell in weighted mode, mean cell volume otherwise.
inline double reference_volume(const Grid& g, bool weighted) {
    return pi * g.ghi[1] * g.dx[1] * g.dx[0] * (weighted ? 2 : 1);
}

inline double volume(const Grid& g, int c, const Nozzle& nozzle) {
    int j = g.i0[1] + c / g.n_local[0];
    double lo = j * g.dx[1], hi = (j + 1) * g.dx[1];
    double a = g.lo[0] + (c % g.n_local[0]) * g.dx[0], b = a + g.dx[0];
    if (!nozzle.active() || a >= nozzle.end) return area(lo, hi) * g.dx[0];
    // Integrate the clipped annulus exactly. Split at both ring crossings.
    double end = std::min(b, nozzle.end), v = (b - end) * area(lo, hi);
    double ra = nozzle.at(a), rb = nozzle.at(end);
    if (ra > rb) std::swap(ra, rb);
    if (ra >= hi) return v + (end - a) * area(lo, hi);
    if (rb <= lo) return v;
    if (ra == rb) return v + (end - a) * area(lo, ra);
    double l = std::max(lo, ra), h = std::min(hi, rb);
    double integral = (h - l) * (area(lo, l) + pi * (h - l) * (h + 2 * l) / 3);
    integral += (rb - h) * area(lo, hi);
    return v + (end - a) * integral / (rb - ra);
}
} // namespace dsmc::axis
