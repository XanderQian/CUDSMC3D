#!/usr/bin/env python3
"""Plot 2-D Quadtree AMR cylinder cross-flow (64x64 root -> max_level 4):
  (a) Quadtree refinement level map (0..4) + quadtree cell edges
  (b) Zoom-in around the cylinder & bow shock showing quadtree cells + density
  (c) High-resolution leaf-reconstructed number density n (1024x1024 equiv.)
  (d) High-resolution leaf-reconstructed local Mach number M (1024x1024 equiv.)
"""
import sys
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection

h5_path  = sys.argv[1] if len(sys.argv) > 1 else "output/cyl_amr_64x64_ma5_004000.h5"
out_path = sys.argv[2] if len(sys.argv) > 2 else "analysis/cyl_amr_64x64_ma5_004000.png"

with h5py.File(h5_path) as f:
    lo   = f["amr_lo"][:] * 1e3          # (N_leaf, 3) in mm
    dx   = f["amr_dx"][:] * 1e3          # (N_leaf, 3) in mm
    lvl  = f["amr_level"][:]             # (N_leaf,)
    nd   = f["amr_number_density"][:]    # (N_leaf,)
    tt   = f["amr_temperature_tr"][:]    # (N_leaf,)
    vel  = f["amr_velocity"][:]          # (N_leaf, 3)
    tt_r = f["temperature_tr"][:][0]     # (64, 64) root fallback for 0/1-particle wake micro-cells

n_leaves = len(lvl)
u_mag = np.linalg.norm(vel, axis=1)
a_snd = np.sqrt(np.maximum(1.4 * 296.8 * tt, 1.0))
mach  = np.where(tt > 1.0, u_mag / a_snd, 0.0)

# Rasterise adaptive leaves onto the finest 1024 x 1024 grid (dx_min = 0.05 mm)
NX, NY = 1024, 1024
L_MM   = 51.2
dx_min = L_MM / NX

grid_lvl  = np.zeros((NY, NX), dtype=np.float32)
grid_nd   = np.zeros((NY, NX), dtype=np.float64)
grid_tt   = np.zeros((NY, NX), dtype=np.float64)
grid_mach = np.zeros((NY, NX), dtype=np.float64)

ix0 = np.clip(np.rint(lo[:, 0] / dx_min).astype(int), 0, NX)
iy0 = np.clip(np.rint(lo[:, 1] / dx_min).astype(int), 0, NY)
ix1 = np.clip(np.rint((lo[:, 0] + dx[:, 0]) / dx_min).astype(int), 0, NX)
iy1 = np.clip(np.rint((lo[:, 1] + dx[:, 1]) / dx_min).astype(int), 0, NY)

for i in range(n_leaves):
    s = (slice(iy0[i], iy1[i]), slice(ix0[i], ix1[i]))
    grid_lvl[s]  = lvl[i]
    grid_nd[s]   = nd[i]
    if tt[i] > 10.0:
        grid_tt[s] = tt[i]
    else:
        rx = min(63, int(lo[i, 0] / (L_MM / 64)))
        ry = min(63, int(lo[i, 1] / (L_MM / 64)))
        grid_tt[s] = tt_r[ry, rx]
    grid_mach[s] = mach[i]

# Mask interior of the cylinder (center=(15.0, 25.6) mm, R=5.0 mm)
CX, CY, R_CYL = 15.0, 25.6, 5.0
xs = (np.arange(NX) + 0.5) * dx_min
ys = (np.arange(NY) + 0.5) * dx_min
XX, YY = np.meshgrid(xs, ys)
inside_cyl = (XX - CX)**2 + (YY - CY)**2 < R_CYL**2
grid_nd_m   = np.ma.masked_where(inside_cyl, grid_nd)
grid_tt_m   = np.ma.masked_where(inside_cyl, grid_tt)
grid_mach_m = np.ma.masked_where(inside_cyl, grid_mach)

# Build quadtree cell boundary segments for wireframes
x0, y0 = lo[:, 0], lo[:, 1]
x1, y1 = x0 + dx[:, 0], y0 + dx[:, 1]
segs = np.empty((4 * n_leaves, 2, 2), dtype=np.float32)
segs[0::4, 0, 0] = x0; segs[0::4, 0, 1] = y0; segs[0::4, 1, 0] = x1; segs[0::4, 1, 1] = y0
segs[1::4, 0, 0] = x1; segs[1::4, 0, 1] = y0; segs[1::4, 1, 0] = x1; segs[1::4, 1, 1] = y1
segs[2::4, 0, 0] = x1; segs[2::4, 0, 1] = y1; segs[2::4, 1, 0] = x0; segs[2::4, 1, 1] = y1
segs[3::4, 0, 0] = x0; segs[3::4, 0, 1] = y1; segs[3::4, 1, 0] = x0; segs[3::4, 1, 1] = y0

fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.8), constrained_layout=True)
extent = [0.0, L_MM, 0.0, L_MM]

# (a) Quadtree refinement level + mesh wireframe
ax = axes[0, 0]
im0 = ax.imshow(grid_lvl, origin="lower", aspect="equal", extent=extent,
                cmap="YlGnBu", vmin=0, vmax=4, interpolation="nearest")
lc0 = LineCollection(segs, colors="black", linewidths=0.18, alpha=0.55)
ax.add_collection(lc0)
ax.add_patch(Circle((CX, CY), R_CYL, facecolor="#e6e6e6", edgecolor="red", lw=1.2, zorder=5))
ax.set_xlim(0, L_MM); ax.set_ylim(0, L_MM)
ax.set_title(f"(a) Quadtree AMR Level (0..4) — {n_leaves:,} leaves (root 64×64 = 4,096)")
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
cb0 = fig.colorbar(im0, ax=ax, ticks=[0, 1, 2, 3, 4], fraction=0.046, pad=0.02)
cb0.set_label("Refinement level")

# (b) Zoom-in on bow shock & cylinder cut-cell boundary with quadtree mesh overlay
ax = axes[0, 1]
im1 = ax.imshow(grid_nd_m, origin="lower", aspect="equal", extent=extent,
                cmap="viridis", vmin=0.0, vmax=8.5e22, interpolation="nearest")
lc1 = LineCollection(segs, colors="white", linewidths=0.35, alpha=0.65)
ax.add_collection(lc1)
ax.add_patch(Circle((CX, CY), R_CYL, facecolor="#333333", edgecolor="cyan", lw=1.5, zorder=5))
ax.set_xlim(4.0, 24.0); ax.set_ylim(15.6, 35.6)
ax.set_title("(b) Zoom-in: Bow Shock & Cut-Cell Quadtree Mesh ($\\Delta x_4 = 50\\,\\mu\\mathrm{m}$)")
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
fig.colorbar(im1, ax=ax, label="n [1/m³]", fraction=0.046, pad=0.02)

# (c) Full-domain number density
ax = axes[1, 0]
im2 = ax.imshow(grid_nd_m, origin="lower", aspect="equal", extent=extent,
                cmap="viridis", vmin=0.0, vmax=8.5e22, interpolation="nearest")
ax.add_patch(Circle((CX, CY), R_CYL, facecolor="#d9d9d9", edgecolor="black", lw=1.0, zorder=5))
ax.set_xlim(0, L_MM); ax.set_ylim(0, L_MM)
ax.set_title("(c) Number Density $n$ [$\\mathrm{m^{-3}}$] (1024×1024 effective resolution)")
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
fig.colorbar(im2, ax=ax, label="n [1/m³]", fraction=0.046, pad=0.02)

# (d) Full-domain translational temperature T_tr & Mach contours
ax = axes[1, 1]
im3 = ax.imshow(grid_tt_m, origin="lower", aspect="equal", extent=extent,
                cmap="inferno", vmin=150.0, vmax=1850.0, interpolation="nearest")
ax.add_patch(Circle((CX, CY), R_CYL, facecolor="#d9d9d9", edgecolor="black", lw=1.0, zorder=5))
ax.set_xlim(0, L_MM); ax.set_ylim(0, L_MM)
ax.set_title("(d) Translational Temperature $T_{\\mathrm{tr}}$ [K]")
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
fig.colorbar(im3, ax=ax, label="T_tr [K]", fraction=0.046, pad=0.02)

counts = [int(np.sum(lvl == k)) for k in range(5)]
fig.suptitle(
    f"GPU-Native 2-D Quadtree AMR Cylinder Cross-Flow (Ma=5.0, Kn_D=0.01, root 64×64, max_level=4)\n"
    f"Leaves by level: L0={counts[0]}, L1={counts[1]}, L2={counts[2]}, L3={counts[3]}, L4={counts[4]} "
    f"(total {n_leaves:,} vs 1,048,576 uniform 1024²)",
    fontsize=12, fontweight="bold"
)
fig.savefig(out_path, dpi=160)
print("saved", out_path, "counts per level:", counts)
