#!/usr/bin/env python3
"""Render drag-case HDF5 snapshots into a flow-field GIF.

Panels: number_density (bow pile-up + wake void) and u_x (drift + wake
deficit).  The pinned circle (r=0.25 mm at domain centre) is overlaid.
Per-frame annotation: step + instantaneous drift speed u_p (from the
run log mom_x / M_gas) and s = u_p/c0.

Usage: python drag_flow_gif.py output/drag_fig3_anim_*.h5
"""
import sys, glob, re
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
import io, os

LX = LY = 4.0e-3; LZ = 7.8125e-6
R = 2.5e-4; XC = YC = 2.0e-3
N0 = 3.54e21; M_AR = 66.3e-27; KB = 1.380649e-23; T0 = 273.0
C0 = np.sqrt(2*KB*T0/M_AR)
M_GAS = N0*M_AR*LX*LY*LZ

def step_of(path):
    m = re.search(r"_(\d+)\.h5$", path)
    return int(m.group(1)) if m else 0

def up_at(step, log="output/drag_fig3_anim.log"):
    """Instantaneous drift speed from mom_x in the diag log."""
    if not os.path.exists(log): return None
    st, mx = [], []
    for line in open(log):
        m = re.search(r"step (\d+) \| N=\S+  mom=\((\S+)", line)
        if m: st.append(int(m.group(1))); mx.append(float(m.group(2)))
    if not st: return None
    i = np.searchsorted(np.array(st), step)
    i = min(i, len(mx)-1)
    return mx[i]/M_GAS

files = sorted(glob.glob(sys.argv[1] if len(sys.argv)>1 else
                         "output/drag_fig3_anim_*.h5"), key=step_of)
print(f"{len(files)} frames")
if not files: sys.exit(1)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
frames = []
for path in files:
    f = h5py.File(path, "r")
    nd = f["number_density"][0]          # (ny, nx)
    ux = f["velocity"][0, :, :, 0]
    f.close()
    st = step_of(path)
    up = up_at(st)
    s_lab = f"s = {up/C0:.3f}" if up else ""

    for ax in axes: ax.clear()
    ex = [0, LX*1e3, 0, LY*1e3]
    im0 = axes[0].imshow(nd/N0, origin="lower", extent=ex,
                         cmap="viridis", vmin=0, vmax=3.5)
    axes[0].set_title("number density  $n/n_0$")
    ux_n = ux/up if (up and up > 5) else ux*0.0
    im1 = axes[1].imshow(ux_n, origin="lower", extent=ex,
                         cmap="RdBu_r", vmin=-0.5, vmax=1.1)
    axes[1].set_title("$u_x/u_p$  (wake deficit)")
    for ax in axes:
        ax.add_patch(Circle((XC*1e3, YC*1e3), R*1e3, fc="k", ec="w", lw=0.6))
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.suptitle(f"Ar 13.33 Pa drift past pinned cylinder  |  "
                 f"step {st}   u_p={up:.0f} m/s   {s_lab}" if up else f"step {st}")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    frames.append(Image.open(buf).copy())
    print(f"  frame step={st} u_p={up and round(up,1)} nd_range=({nd.min()/N0:.2f},{nd.max()/N0:.2f})")

out = "output/drag_flow.gif"
frames[0].save(out, save_all=True, append_images=frames[1:],
               duration=200, loop=0)
print("wrote", out)
