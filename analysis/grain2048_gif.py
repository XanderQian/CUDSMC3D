#!/usr/bin/env python3
"""grain2048 equal-aspect GIF: density, local Mach, and |u| stacked vertically
with 1:1 physical aspect ratio (204.8 mm x 51.2 mm = 4:1) and 64 circular
grain outlines parsed from the solver log + initial YAML.
"""
import glob, re, os
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation, PillowWriter

R_GRAIN = 1.0          # mm (r = 0.001 m)
DT      = 1.0e-8       # s
EXTENT  = [0.0, 204.8, 0.0, 51.2]   # mm

def parse_init_positions(yaml_path="examples/grain_cloud_2048x512.yaml"):
    pos = []
    if not os.path.exists(yaml_path):
        return np.zeros((0, 2))
    for line in open(yaml_path):
        m = re.search(r"center:\s*\[([\d.eE+-]+),\s*([\d.eE+-]+),", line)
        if m:
            pos.append([float(m.group(1)) * 1e3, float(m.group(2)) * 1e3])
    return np.array(pos)

def parse_log_positions(log_path="/tmp/grain2048.log"):
    by_step = {}
    if not os.path.exists(log_path):
        return by_step
    lines = open(log_path).read().splitlines()
    i = 0
    while i < len(lines):
        m = re.search(r"step\s+(\d+)\s*\|", lines[i])
        if m:
            step = int(m.group(1))
            pts = []
            j = i + 1
            while j < len(lines) and len(pts) < 64:
                if re.search(r"step\s+\d+\s*\|", lines[j]):
                    break
                mb = re.search(r"body(\d+)\s+.*c=\(([^)]+)\)", lines[j])
                if mb:
                    xyz = [float(v) for v in mb.group(2).split()]
                    pts.append((int(mb.group(1)), xyz[0] * 1e3, xyz[1] * 1e3))
                j += 1
            if pts:
                pts.sort(key=lambda t: t[0])
                by_step[step] = np.array([[x, y] for _, x, y in pts])
            i = j
        else:
            i += 1
    return by_step

files = sorted(glob.glob("output/grain_cloud_2048x512_*.h5"),
               key=lambda f: int(re.search(r"_(\d+)\.h5$", f).group(1)))
if not files:
    raise SystemExit("No output/grain_cloud_2048x512_*.h5 files found")

steps = [int(re.search(r"_(\d+)\.h5$", f).group(1)) for f in files]
pos_by_step = parse_log_positions("/tmp/grain2048.log")
pos_init    = parse_init_positions()

def get_pos(step):
    if step in pos_by_step:
        return pos_by_step[step]
    if pos_by_step:
        nearest = min(pos_by_step.keys(), key=lambda s: abs(s - step))
        return pos_by_step[nearest]
    return pos_init

def load_frame(fn):
    with h5py.File(fn) as f:
        n   = f["number_density"][:][0]
        T   = f["temperature_tr"][:][0]
        vel = f["velocity"][:][0]
    u = np.linalg.norm(vel, axis=2)
    a = np.sqrt(np.maximum(1.4 * 296.8 * T, 1.0))
    M = np.where(T > 1.0, u / a, 0.0)
    return n, M, u, T

# Pre-load frames for consistent colour scales and fast rendering
frames = [load_frame(fn) for fn in files]

fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), constrained_layout=True)
n0, M0, u0, T0 = frames[0]
p0 = get_pos(steps[0])

specs = [
    (axes[0], n0, "viridis", 0.0, 9.0e22, "Number density $n$ [$\\mathrm{m^{-3}}$]", "n [1/m³]"),
    (axes[1], M0, "magma",   0.0, 3.2,    "Local Mach number $M$",                    "M"),
    (axes[2], u0, "turbo",   0.0, 1250.0, "Speed $|\\mathbf{u}|$ [m/s]",              "|u| [m/s]"),
]

ims = []
circle_groups = []
for ax, data, cmap, vmin, vmax, ttl, clab in specs:
    im = ax.imshow(data, origin="lower", aspect="equal", cmap=cmap,
                   extent=EXTENT, vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_title(ttl, fontsize=11)
    ax.set_ylabel("y [mm]")
    fig.colorbar(im, ax=ax, label=clab, pad=0.012, fraction=0.025)
    circles = []
    for (x, y) in p0:
        c = Circle((x, y), R_GRAIN, facecolor="#d9d9d9", edgecolor="black", lw=0.6, zorder=5)
        ax.add_patch(c)
        circles.append(c)
    ims.append(im)
    circle_groups.append(circles)

axes[-1].set_xlabel("x [mm]")
supt = fig.suptitle("", fontsize=12, fontweight="bold")

def update(idx):
    step = steps[idx]
    n, M, u, _ = frames[idx]
    pts = get_pos(step)
    for im, arr in zip(ims, (n, M, u)):
        im.set_array(arr)
    for circles in circle_groups:
        for c, (x, y) in zip(circles, pts):
            c.center = (x, y)
    supt.set_text(
        f"64 Finite-Size Grains (2048×512, Ma=3.0, Kn_D=0.05, ppc=100) — "
        f"step {step}  (t = {step * DT * 1e3:.3f} ms)"
    )
    return ims + [supt]

update(len(files) - 1)
latest_png = f"analysis/grain2048_{steps[-1]:06d}_equal.png"
fig.savefig(latest_png, dpi=150)
print("saved latest equal-aspect frame:", latest_png)

ani = FuncAnimation(fig, update, frames=range(len(files)), blit=False)
gif_path = "analysis/grain2048.gif"
ani.save(gif_path, writer=PillowWriter(fps=2))
print(f"saved {gif_path} ({len(files)} frames: steps {steps})")
