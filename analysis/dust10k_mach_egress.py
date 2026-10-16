#!/usr/bin/env python3
"""Late egress frames: grain cloud over local Mach field."""
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = [85000, 90000, 95000]
fig, axes = plt.subplots(3, 1, figsize=(15, 11.5), constrained_layout=True)
for ax, st in zip(axes, STEPS):
    with h5py.File(f"output/dust10k_xl_{st:06d}.h5") as f:
        vel = f["velocity"][0]; tt = f["temperature_tr"][0]
    mach = np.linalg.norm(vel, axis=2) / np.sqrt(np.maximum(1.4*296.8*tt, 1.0))
    with h5py.File(f"output/dust10k_xl_pp_{st:06d}.h5") as f:
        c = f["coords"][:] * 1e3
        v = np.linalg.norm(f["velocity"][:], axis=1) if len(f["coords"]) else np.zeros(0)
    im = ax.imshow(mach, origin='lower', cmap='turbo',
                   extent=[0, 204.8, 0, 51.2], vmin=0, vmax=3.5, aspect='auto')
    ax.scatter(c[:,0], c[:,1], c=v, cmap='plasma', s=6,
               vmin=0, vmax=160, edgecolors='k', linewidths=0.15)
    ax.set_xlim(40, 204.8); ax.set_ylim(0, 51.2); ax.set_aspect('equal')
    ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')
    ax.set_title(f'step {st}  t={st*1e-5:.2f} ms — Mach + grains (N={len(c)}, '
                 f'|v| mean {v.mean() if len(v) else 0:.0f} m/s)')
    fig.colorbar(im, ax=ax, label='Mach', shrink=0.85)
fig.savefig('analysis/dust10k_mach_egress.png', dpi=170)
print('wrote analysis/dust10k_mach_egress.png')
