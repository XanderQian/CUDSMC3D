#!/usr/bin/env python3
"""grain2048 speed slice: |u| and u_x with grain outlines + quiver.

Usage: python analysis/grain2048_speed.py <h5> <pos_file> <out.png>
"""
import sys, re
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

h5_path, pos_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
R_GRAIN = 0.001

with h5py.File(h5_path) as f:
    vel = f["velocity"][:][0]         # (ny, nx, 3)

pos = []
for line in open(pos_path):
    m = re.search(r"c=\(([^)]+)\)", line)
    if m:
        pos.append([float(v) for v in m.group(1).split()])
pos = np.array(pos)[:, :2]

u = np.linalg.norm(vel, axis=2)
ux = vel[:, :, 0]

fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.4), constrained_layout=True)
extent = [0, 204.8, 0, 51.2]

for ax, data, cmap, ttl in [
    (axes[0], ux, "RdBu_r", "u_x [m/s]"),
    (axes[1], u,  "viridis", "|u| [m/s]"),
]:
    im = ax.imshow(data, origin="lower", aspect="equal", cmap=cmap,
                   extent=extent,
                   vmin=(0 if cmap != "RdBu_r" else -300),
                   vmax=(1400 if cmap == "viridis" else 1100))
    for (x, y) in pos:
        ax.add_patch(Circle((x*1e3, y*1e3), R_GRAIN*1e3,
                            facecolor="#d9d9d9", ec="k", lw=0.6))
    ax.set_title(ttl); ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.colorbar(im, ax=ax, pad=0.012, fraction=0.025)

xs = np.linspace(0, 204.8, vel.shape[1]); ys = np.linspace(0, 51.2, vel.shape[0])
s = 40
for ax in axes:
    ax.quiver(xs[::s], ys[::s], vel[::s, ::s, 0], vel[::s, ::s, 1],
              color="w", scale=8e3, width=0.0015)

fig.suptitle("grain cloud 2048x512  Ma=3.0  Kn_D=0.05  ppc=100")
fig.savefig(out_path, dpi=140)
print("saved", out_path)
