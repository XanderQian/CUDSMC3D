#!/usr/bin/env python3
"""shock-dust GIF: number_density slice + dust grain scatter."""
import csv, numpy as np, h5py, glob, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

files = sorted(glob.glob("output/shockdust_*.h5"),
               key=lambda f: int(re.search(r"shockdust_(\d+)", f).group(1)))
# steps of interest: those that match HDF5 output frames
steps = [int(re.search(r"shockdust_(\d+)", f).group(1)) for f in files]
set_steps = set(steps)

# Load traj rows whose step matches the h5 frames (avoid full pandas dependency)
print("Loading traj rows for steps:", sorted(set_steps))
data = {s: {"x": [], "y": []} for s in set_steps}
with open("output/shockdust_traj.csv") as fh:
    rd = csv.DictReader(fh)
    for row in rd:
        s = int(row["step"])
        if s in set_steps:
            data[s]["x"].append(float(row["x"]))
            data[s]["y"].append(float(row["y"]))

for s in set_steps:
    data[s]["x"] = np.array(data[s]["x"], dtype=np.float64) * 1e3
    data[s]["y"] = np.array(data[s]["y"], dtype=np.float64) * 1e3

fig, ax = plt.subplots(figsize=(12, 3.4), constrained_layout=True)
with h5py.File(files[0]) as f:
    n0 = f["number_density"][:]
nref = float(n0[0].mean())
im = ax.imshow(n0[0].T, origin="lower", aspect="auto",
               extent=[0, 400, 0, 25], cmap="viridis",
               vmin=0.8*nref, vmax=2.5*nref)
fig.colorbar(im, ax=ax, label="n [1/m^3]")
sc = ax.scatter([], [], s=0.3, c="r", alpha=0.35, linewidths=0)
ttl = ax.set_title("")
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")

def update(idx):
    fn = files[idx]
    step = steps[idx]
    with h5py.File(fn) as f:
        n = f["number_density"][:]
    im.set_array(n[0].T)
    sc.set_offsets(np.c_[data[step]["x"], data[step]["y"]])
    ttl.set_text(f"shock-dust  n0=5.2e23 Kn=1e-4 Ma=2.5  "
                 f"step {step}  (t={step*1e-8*1e3:.3f} ms)")
    return im, sc, ttl

ani = FuncAnimation(fig, update, frames=range(len(files)), blit=False)
ani.save("analysis/shockdust.gif", writer=PillowWriter(fps=2))
print("saved analysis/shockdust.gif (%d frames)" % len(files))
