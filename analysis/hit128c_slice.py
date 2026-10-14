#!/usr/bin/env python3
"""hit128c cloud plots: z-mid slices of |u|, M_t, T_tr, n/n0."""
import sys
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fn = sys.argv[1] if len(sys.argv) > 1 else "output/hit128c_020000.h5"
f = h5py.File(fn, "r")
u = f["velocity"][:]                    # (z,y,x,3)
Ttr = f["temperature_tr"][:]
n = f["number_density"][:]
step = fn.split("_")[-1].split(".")[0]

iz = 64
umag = np.sqrt((u[iz]**2).sum(-1))
kB, m, gam = 1.380649e-23, 4.65e-26, 1.4
a = np.sqrt(gam*kB*Ttr[iz]/m)
M = umag / a
n0 = 5.06e22
L = 0.0256
ext = [0, L*1e3, 0, L*1e3]              # mm
xax = np.linspace(0, L, u.shape[2])*1e3
yax = np.linspace(0, L, u.shape[1])*1e3

fig, ax = plt.subplots(2, 2, figsize=(11, 9.6), constrained_layout=True)
kw = dict(origin="lower", extent=ext, interpolation="bilinear")

im = ax[0,0].imshow(umag, **kw, cmap="turbo")
fig.colorbar(im, ax=ax[0,0], label="|u| [m/s]")
ax[0,0].set_title(f"|u|  mean {umag.mean():.0f} m/s")
st = 8                                  # quiver decimation
ax[0,0].quiver(xax[::st], yax[::st], u[iz,::st,::st,0],
               u[iz,::st,::st,1], color="k", scale=1200, width=0.002)

im = ax[0,1].imshow(M, **kw, cmap="inferno")
fig.colorbar(im, ax=ax[0,1], label="M")
ax[0,1].set_title(f"local Mach  max {M.max():.2f}")

im = ax[1,0].imshow(Ttr[iz], **kw, cmap="RdYlBu_r")
fig.colorbar(im, ax=ax[1,0], label="T_tr [K]")
ax[1,0].set_title(f"T_tr  mean {Ttr[iz].mean():.0f} K")

im = ax[1,1].imshow(n[iz]/n0, **kw, cmap="viridis")
fig.colorbar(im, ax=ax[1,1], label="n/n0")
ax[1,1].set_title(f"density  max/min {n[iz].max()/n0:.2f}/{n[iz].min()/n0:.2f}")

for a_ in ax.flat:
    a_.set_xlabel("x [mm]"); a_.set_ylabel("y [mm]")
fig.suptitle(f"hit128c forced-HIT  z=mid  step {int(step)} "
             f"(t={int(step)*1e-8*1e3:.2f} ms)")
out = fn.replace(".h5", "_slice.png")
fig.savefig(out, dpi=160)
print("wrote", out)
