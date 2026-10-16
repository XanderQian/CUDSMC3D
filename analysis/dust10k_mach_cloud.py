#!/usr/bin/env python3
"""Latest frame: grain cloud over local Mach number field."""
import sys, numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = [15000, 30000] if len(sys.argv) < 2 else [int(sys.argv[1])]
fig, axes = plt.subplots(len(STEPS), 1,
                         figsize=(15, 4.2*len(STEPS)),
                         constrained_layout=True)
axes = np.atleast_1d(axes)
for ax, st in zip(axes, STEPS):
    with h5py.File(f"output/dust10k_2048x512_{st:06d}.h5") as f:
        vel = f["velocity"][0]                    # (ny,nx,3)
        tt  = f["temperature_tr"][0]
    mach = np.linalg.norm(vel, axis=2) / np.sqrt(np.maximum(1.4*296.8*tt, 1.0))
    with h5py.File(f"output/dust10k_pp_{st:06d}.h5") as f:
        c = f["coords"][:] * 1e3
        v = np.linalg.norm(f["velocity"][:], axis=1)
    im = ax.imshow(mach, origin='lower', cmap='turbo',
                   extent=[0, 204.8, 0, 51.2], vmin=0, vmax=3.5,
                   aspect='auto')
    ax.scatter(c[:,0], c[:,1], c=v, cmap='plasma', s=6,
               vmin=0, vmax=120,
               edgecolors='k', linewidths=0.15)
    ax.set_xlim(0, 204.8); ax.set_ylim(0, 51.2); ax.set_aspect('equal')
    ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')
    ax.set_title(f'step {st}  t={st*1e-5:.3f} ms — Mach field + 10k grains (|v|, plasma)')
    fig.colorbar(im, ax=ax, label='Mach', shrink=0.85)
fig.savefig('analysis/dust10k_mach_cloud.png', dpi=170)
print('wrote analysis/dust10k_mach_cloud.png')
