#!/usr/bin/env python3
"""grain2048 slice: gas fields + 64 finite-size grain outlines.

Usage: python analysis/grain2048_slice.py <h5> <pos_file> <out.png>
  <pos_file>: lines like "c=(x y z)" parsed from the diag log body lines.
"""
import sys, re
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

h5_path, pos_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
R_GRAIN = 0.001        # m, grain radius (matches generator)

with h5py.File(h5_path) as f:
    n   = f["number_density"][:][0]   # (ny, nx)
    T   = f["temperature_tr"][:][0]
    vel = f["velocity"][:][0]         # (ny, nx, 3)

pos = []
for line in open(pos_path):
    m = re.search(r"c=\(([^)]+)\)", line)
    if m:
        pos.append([float(v) for v in m.group(1).split()])
pos = np.array(pos)[:, :2]            # (x,y) in m

# local Mach: |u| / sqrt(gamma k T / m), N2
u  = np.linalg.norm(vel, axis=2)
a  = np.sqrt(1.4 * 296.8 * T)         # R_specific = 296.8 J/kg/K
M  = u / a

fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), constrained_layout=True)
extent = [0, 204.8, 0, 51.2]          # mm

for ax, data, cmap, ttl, lab in [
    (axes[0], n,   "viridis", "number density", "n [1/m3]"),
    (axes[1], M,   "magma",   "local Mach",     "M"),
    (axes[2], T,   "plasma",  "T_tr",           "T [K]"),
]:
    im = ax.imshow(data, origin="lower", aspect="equal", cmap=cmap,
                   extent=extent)
    for (x, y) in pos:
        ax.add_patch(Circle((x*1e3, y*1e3), R_GRAIN*1e3,
                            facecolor="#d9d9d9", ec="k", lw=0.6))
    ax.set_title(ttl); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.colorbar(im, ax=ax, label=lab, pad=0.012, fraction=0.025)

# decimate quiver over velocity
nx, ny = vel.shape[1], vel.shape[0]
xs = np.linspace(0, 204.8, nx); ys = np.linspace(0, 51.2, ny)
skip = 40
axes[0].quiver(xs[::skip], ys[::skip],
               vel[::skip, ::skip, 0], vel[::skip, ::skip, 1],
               color="w", scale=8e3, width=0.0015)

fig.suptitle("grain cloud 2048x512  Ma=3.0  Kn_D=0.05  ppc=100  "
             f"N_body={len(pos)}")
fig.savefig(out_path, dpi=140)
print("saved", out_path)
