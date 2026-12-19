// parallel/balance.hpp — dynamic load balancing over the Cartesian rank
// decomposition (Phase A: non-uniform product cuts).
//
// The rank topology stays a `dims[0] x dims[1] x dims[2]` product of
// contiguous blocks — every face still abuts exactly ONE neighbour, so
// the whole migration/exchange machinery is untouched.  Only the per-axis
// cell-boundary tables move: cuts[d][c] is the global index of the first
// cell of the rank at Cartesian coordinate c along axis d.
//
// `partition_axis` is the pure host piece (unit-testable without MPI):
// given per-column weights w[0..n) and a per-slab width cap `caps[p]`
// (the allocation limit of the rank that will own slab p — the solver
// pads cell arrays by `balance.grow` x the initial slab width), it picks
// cut positions so each of the `P` slabs carries ~W_remaining/P_remaining
// weight.  Slab widths are clamped to [1, caps[p]] so a repartition can
// never overflow a rank's buffers, at the price of a sub-optimal split
// on hot spots.
//
// Deterministic: every rank runs the same greedy walk over the same
// Allreduce'd weights, so all ranks agree on the cuts — no broadcast
// step needed at all.
#pragma once

#include <algorithm>
#include <numeric>
#include <vector>
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

/// Weighted equi-partition of a 1-D cell axis into `P` contiguous slabs.
/// `caps[p]` = maximum width (in cells) of slab p — the destination rank's
/// per-axis buffer capacity.  Returns P+1 boundaries: cuts[0]=0,
/// cuts[P]=n, strictly increasing.  Returns an EMPTY vector when the caps
//  cannot hold the axis (sum caps < n) — the caller then keeps the old
/// cuts instead of overflowing a rank's allocation.
///
/// Greedy walk with a running remainder target: after each cut the target
/// is recomputed as remaining_weight / remaining_slabs, so a cap-clamped
/// slab shifts its deficit onto the following slabs instead of drifting.
/// The window bounds each round also enforce "leave >= 1 cell per
/// remaining slab" and "leave <= sum(caps) for the remaining slabs", which
/// keeps every choice feasible end-to-end.
inline std::vector<Index> partition_axis(const double* w, Index n,
                                         const Index* caps, int P) {
    std::vector<Index> cuts(static_cast<std::size_t>(P) + 1);
    cuts.front() = 0;
    cuts.back()  = n;
    if (P <= 1 || n <= 1) return cuts;
    const double W = std::accumulate(w, w + n, 0.0);
    if (!(W > 0.0) || n < P) {                    // degenerate: even split
        for (int p = 1; p < P; ++p)
            cuts[p] = static_cast<Index>(
                (static_cast<long long>(p) * n) / P);
        return cuts;
    }
    // suffix capacity sums -> feasibility + lookahead bounds
    std::vector<long long> cap_suf(static_cast<std::size_t>(P) + 1, 0);
    for (int p = P - 1; p >= 0; --p)
        cap_suf[p] = cap_suf[p + 1] + std::max<Index>(caps[p], 1);
    if (cap_suf[0] < n) return {};                // cannot fit within caps

    double remaining = W;
    Index  start = 0;
    for (int p = 0; p < P - 1; ++p) {
        const int    left    = P - p;            // slabs incl. current
        const double target  = remaining / left;
        // >=1 cell this slab, and leave at most cap_suf[p+1] cells for the
        // remaining slabs (otherwise they could not fit their caps).
        const Index  min_cut = std::max(start + 1,
                         n - static_cast<Index>(cap_suf[p + 1]));
        // <= caps[p] cells this slab, and leave at least (left-1) cells.
        const Index  max_cut = std::min(start + std::max<Index>(caps[p], 1),
                                        n - static_cast<Index>(left - 1));
        // Scan for the crossing point nearest the target: once the running
        // sum reaches it, keep whichever of the cuts before/after cell i
        // lands closer.
        double acc = 0.0;
        Index  c   = max_cut;
        for (Index i = start; i < max_cut; ++i) {
            const double prev = acc;
            acc += w[i];
            if (acc >= target) {
                c = (target - prev <= acc - target)
                    ? std::max(i, min_cut) : i + 1;
                break;
            }
        }
        c = std::clamp(c, min_cut, max_cut);
        double slab_w = 0.0;
        for (Index i = start; i < c; ++i) slab_w += w[i];
        cuts[p + 1] = c;
        remaining  -= slab_w;
        start       = c;
    }
    return cuts;
}

} // namespace dsmc
