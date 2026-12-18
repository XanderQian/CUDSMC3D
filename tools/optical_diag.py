#!/usr/bin/env python3
"""Project axisymmetric cluster output and extract size distributions.

    python tools/optical_diag.py --self-test
    python tools/optical_diag.py jet_000200.h5 -o optics.npz \
        --station z1D --csv sizes.csv --plot sizes.png

Lengths are in m. Projection arrays are [x, y] (nonnegative impact
parameters), D_p is [x, r]. Both column densities have units m^-2.
To obtain phase shift or scattered intensity, apply the experiment's
optical constants. Requires numpy and h5py, plus matplotlib for --plot.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def forward_abel(r, f, y=None):
    """Exactly project the linear interpolant on radial knots r along the last axis.

    The first knot is on the axis and the profile is zero outside the last.
    The substitution s = sqrt(r^2-y^2) removes the singularity. Each segment
    needs only the integrals of 1 and sqrt(s^2+y^2) with respect to s.
    """
    r, f = np.asarray(r, dtype=float), np.asarray(f, dtype=float)
    if (r.ndim != 1 or r.size < 2 or r[0] != 0 or not np.all(np.diff(r) > 0)
            or not np.isfinite(r[-1]) or not f.ndim or f.shape[-1] != r.size):
        raise ValueError("expected increasing knots from r=0 matching the last axis of f")
    y = r if y is None else np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("impact parameters must be finite")
    # Block the projection matrix so even fine grids need only O(nr) scratch.
    profiles = f.reshape(-1, len(r))
    out = np.empty((len(profiles), y.size))
    for start in range(0, y.size, 128):
        targets = np.abs(y.ravel()[start:start + 128])
        weights = np.zeros((len(targets), len(r)))
        for row, p in zip(weights, targets):
            if p >= r[-1]:
                continue
            k = np.searchsorted(r, p, side="right") - 1
            left, b = r[k:-1], r[k + 1:]
            a = np.maximum(left, p)
            s0 = np.sqrt((a - p) * (a + p))
            s1 = np.sqrt((b - p) * (b + p))
            # Rationalized differences and log1p retain precision in thin shells.
            ds = (b - a) * (b + a) / (s1 + s0)
            log_term = p*p * np.log1p((b - a + ds) / (a + s0)) if p else 0.
            integral_r = .5 * (b * ds + (b - a) * s0 + log_term)
            right_weight = (integral_r - left * ds) / (b - left)
            row[k:-1] += ds - right_weight
            row[k + 1:] += right_weight
        out[:, start:start + len(targets)] = profiles @ (2 * weights.T)
    return out.reshape(f.shape[:-1] + y.shape)


def polydispersity(rayleigh_clu_m2, n_clu, mean_size):
    """Cluster-only <N^2>/<N>^2. Undefined in cells without clusters."""
    denom = np.asarray(n_clu) * np.square(mean_size)
    return np.divide(rayleigh_clu_m2, denom, out=np.full_like(denom, np.nan, dtype=float),
                     where=denom > 0)


def read_optics(path):
    """Read a CUDSMC3D (1, nr, nx) ring grid and return SI optical diagnostics."""
    import h5py

    with h5py.File(path) as h:
        required = ("n_atom", "rayleigh_m2", "rayleigh_clu_m2", "n_clu", "N_ave")
        if "radial_weight" not in h or not all(k in h for k in required):
            raise ValueError("expected axisymmetric cluster output with Rayleigh moments")
        nz, nr, nx = h["n_atom"].shape
        if nz != 1 or any(h[k].shape != (1, nr, nx) for k in required):
            raise ValueError("inconsistent (1, nr, nx) field dimensions")
        dx, dr, _ = h.attrs["spacing"]
        x0, r0, _ = h.attrs["origin"]
        if r0 != 0 or dx <= 0 or dr <= 0:
            raise ValueError("expected positive cell widths with the axis at r=0")
        atoms, m2, clu_m2, n_clu, mean = (h[k][0].T for k in required)

    x = x0 + dx * (np.arange(nx) + .5)
    r = dr * (np.arange(nr) + .5)
    y = dr * np.arange(nr + 1)
    # Reflect about the axis and hold the outermost sample to the domain edge.
    knots = np.r_[0., r, nr * dr]
    profiles = np.pad(np.stack((atoms, m2)), ((0, 0), (0, 0), (1, 1)), mode="edge")
    phase, rayleigh = forward_abel(knots, profiles, y)
    return dict(x=x, r=r, y=y, abel_n_atom=phase, abel_rayleigh_m2=rayleigh,
                D_p=polydispersity(clu_m2, n_clu, mean))


def read_csd(path, name):
    """Return station metadata and per-bin number densities f[radial, size]."""
    import h5py

    with h5py.File(path) as h:
        st = h["csd"][name]
        data = {key: st[key][...] for key in ("size_edges", "radial_edges", "volume", "f")}
        data.update(st.attrs.items())
    if data["f"].shape != (len(data["radial_edges"]) - 1, len(data["size_edges"]) - 1):
        raise ValueError("station dimensions do not match bin edges")
    return data


def write_csv(st, path):
    with path.open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["x_m", "dx_m", "sample_count", "r_lo_m", "r_hi_m", "volume_m3",
                      "N_lo", "N_hi_exclusive", "number_density_m-3"])
        for j, row in enumerate(st["f"]):
            for k, value in enumerate(row):
                out.writerow([st["x"], st["dx"], st["sample_count"],
                              *st["radial_edges"][j:j+2], st["volume"][j],
                              *st["size_edges"][k:k+2], value])


def plot_csd(st, name, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for j, row in enumerate(st["f"]):
        lo, hi = 1e3 * st["radial_edges"][j:j+2]
        ax.plot(st["size_edges"][:-1], np.where(row > 0, row, np.nan), ".-",
                label=f"{lo:g}–{hi:g} mm")
    ax.set(xscale="log", xlabel="Cluster size N (lower bin edge)",
           ylabel=r"Number density per bin (m$^{-3}$)",
           title=f"{name}   x = {1e3 * st['x']:g} mm   {st['sample_count']} samples")
    if np.any(st["f"] > 0):
        ax.set_yscale("log")
    ax.legend(title="Radius")
    ax.grid(alpha=.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def self_test():
    a = .73
    r = np.linspace(0, 8*a, 8193)
    y = np.linspace(0, 4*a, 301)
    gaussian = forward_abel(r, np.exp(-(r/a)**2), y)
    err_g = np.max(np.abs(gaussian / (np.sqrt(np.pi)*a*np.exp(-(y/a)**2)) - 1))
    radius = 2.7
    r = np.linspace(0, radius, 4097)
    y = np.linspace(0, .999*radius, 301)
    parabola = forward_abel(r, 1 - (r/radius)**2, y)
    exact = 4*radius/3 * (1 - (y/radius)**2)**1.5
    err_p = np.max(np.abs(parabola / exact - 1))
    # Off-knot tangent and both endpoints on a coarse nonuniform grid.
    knots = np.array([0., .11, .63, 1.])
    y = np.array([0., .07, -.63, .99, 1., 1.1])
    s = np.sqrt(np.maximum(0., 1 - y*y))
    exact = s.copy()
    inside = (y != 0) & (np.abs(y) < 1)
    exact[inside] += y[inside]**2 * np.arccosh(1 / np.abs(y[inside]))
    np.testing.assert_allclose(forward_abel(knots, knots, y), exact, atol=2e-15)
    print(f"Abel max relative error  Gaussian {err_g:.3e}  parabolic {err_p:.3e}")
    if not (err_g < 1e-4 and err_p < 1e-4):
        raise AssertionError("Abel accuracy threshold exceeded")


def check_output(path, data):
    """Check real output against identities independent of the Abel routine."""
    import h5py

    with h5py.File(path) as h:
        dr = h.attrs["spacing"][1]
        np.testing.assert_allclose(h["rayleigh_m2"][:],
                                   h["rayleigh_clu_m2"][:] + h["n_mon"][:], rtol=2e-14)
        for key in ("n_atom", "rayleigh_m2"):
            # The central line goes through every complete radial cell twice.
            exact = (2 * dr) * h[key][0].sum(axis=0)
            projection = data["abel_" + key]
            np.testing.assert_allclose(projection[:, 0], exact, rtol=1e-12)
            np.testing.assert_array_equal(projection[:, -1], 0.)
        occupied = h["n_clu"][0].T > 0
        dp = data["D_p"][occupied]
        if not np.all(np.isfinite(dp) & (dp >= 1 - 1e-10)):
            raise AssertionError("invalid cluster polydispersity")
    print(f"Verified Rayleigh moments, central columns and {len(dp)} populated cluster cells")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("-o", "--output", type=Path, help="NPZ file (default INPUT.optics.npz)")
    parser.add_argument("--station", help="station name to include in NPZ")
    parser.add_argument("--csv", type=Path, help="write the selected CSD as CSV")
    parser.add_argument("--plot", type=Path, help="plot the selected CSD (e.g. sizes.png)")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if not args.input:
        if args.self_test:
            return
        parser.error("provide an HDF5 file or --self-test")
    if (args.csv or args.plot) and not args.station:
        parser.error("--csv and --plot require --station")
    output = args.output or args.input.with_suffix(".optics.npz")
    paths = [p.resolve() for p in (args.input, output, args.csv, args.plot) if p]
    if len(paths) != len(set(paths)):
        parser.error("input and output files must all be distinct")
    try:
        data = read_optics(args.input)
        if args.self_test:
            check_output(args.input, data)
        if args.station:
            st = read_csd(args.input, args.station)
            data.update({"csd_" + k: v for k, v in st.items()})
            data["csd_name"] = args.station
            if args.csv:
                write_csv(st, args.csv)
            if args.plot:
                plot_csd(st, args.station, args.plot)
            print(f"{args.station}  {st['sample_count']} samples  f shape {st['f'].shape}")
        with output.open("wb") as stream:
            np.savez_compressed(stream, **data)
        print(f"Wrote {output}  projection shape {data['abel_n_atom'].shape}")
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
