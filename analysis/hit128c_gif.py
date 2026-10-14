#!/usr/bin/env python3
"""hit128c cloud-plot GIF: |u| + local Mach, z-mid slices, fixed scale."""
import numpy as np, h5py, glob, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

d = sys.argv[1] if len(sys.argv) > 1 else "output"
files = sorted(glob.glob(f"{d}/hit128c_*.h5"),
               key=lambda f: int(re.search(r"hit128c_(\d+)", f).group(1)))
L = 0.0256
ext = [0, L*1e3, 0, L*1e3]
kB, m, gam = 1.380649e-23, 4.65e-26, 1.4

fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
kw = dict(origin="lower", extent=ext, interpolation="bilinear")

def load(fn):
    with h5py.File(fn) as f:
        u = f["velocity"][:]; T = f["temperature_tr"][:]
    return u, T

u0, T0 = load(files[0])
iz = u0.shape[0] // 2
xax = np.linspace(0, L, u0.shape[2]) * 1e3
yax = np.linspace(0, L, u0.shape[1]) * 1e3
umax = 140.0                          # fixed scale -> no flicker
Mmax = 0.45

im0 = ax[0].imshow(np.zeros((128, 128)), vmin=0, vmax=umax, cmap="turbo", **kw)
im1 = ax[1].imshow(np.zeros((128, 128)), vmin=0, vmax=Mmax, cmap="inferno", **kw)
fig.colorbar(im0, ax=ax[0], label="|u| [m/s]")
fig.colorbar(im1, ax=ax[1], label="M")
st = 10
qv = ax[0].quiver(xax[::st], yax[::st],
                  np.zeros((13, 13)), np.zeros((13, 13)),
                  color="k", scale=1500, width=0.002)
ttl = fig.suptitle("")
for a in ax:
    a.set_xlabel("x [mm]"); a.set_ylabel("y [mm]")
ax[0].set_title("|u|"); ax[1].set_title("local Mach")

def update(fn):
    step = int(re.search(r"hit128c_(\d+)", fn).group(1))
    u, T = load(fn)
    um = np.sqrt((u[iz]**2).sum(-1))
    a_ = np.sqrt(gam * kB * T[iz] / m)
    im0.set_array(um); im1.set_array(um / a_)
    qv.set_UVC(u[iz, ::st, ::st, 0], u[iz, ::st, ::st, 1])
    ttl.set_text(f"hit128c forced-HIT  z=mid  step {step}  "
                 f"(t={step*1e-8*1e3:.2f} ms, t*={step*1e-8/6.4e-5:.1f})")
    return im0, im1, qv, ttl

ani = FuncAnimation(fig, update, frames=files, blit=False)
ani.save("analysis/hit128c.gif", writer=PillowWriter(fps=2))
print("saved analysis/hit128c.gif  (%d frames)" % len(files))
