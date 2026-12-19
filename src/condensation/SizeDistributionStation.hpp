// Fine cluster size distribution, independent of the eight collision tiers.
#pragma once
#include "numerics/PrecisionTypes.hpp"
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace dsmc::cluster {
inline constexpr int csd_bins = 32 + 11 * 8 + 1;
DSMC_HD inline int csd_bin(int size) {
    if (size <= 32) return size - 1;
    if (size >= 65536) return csd_bins - 1;
    // Extract the octave exactly. CUDA log2(64) can round below 6.
    int e;
    const double mantissa = 2 * frexp(double(size), &e);
    return 32 + 8 * (e - 6) + int(8 * log2(mantissa));
}
inline double csd_edge(int i) {
    if (i <= 32) return i + 1;
    if (i == csd_bins) return std::numeric_limits<double>::infinity();
    return std::ceil(std::exp2(5 + (i - 32) / 8.));
}

struct SizeDistributionStation {
    std::string name;
    double x, dx, r_max;
    int r_bins;
};
inline int csd_size(const std::vector<SizeDistributionStation>& stations) {
    int count = 0;
    for (const auto& station : stations) count += station.r_bins * csd_bins;
    return count;
}
} // namespace dsmc::cluster
