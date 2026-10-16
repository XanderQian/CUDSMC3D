#!/usr/bin/env python3
"""fnum_s=1 vs fnum_s=10 feedback comparison: Mach field + grain cloud."""
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = [("dust10k", "dust10k_pp", "fnum_s = 1, sigma = 1.0"),
         ("dust10k_fb10", "dust10k_fb10_pp", "fnum_s = 10, sigma = 0.7")]
STEPS = [15000, 30000]

fig, axes = plt.subplots(len(STEPS), 2, figsize=(15, 4.4*len(STEPS)),
                         constrained_layout=True, sharex=True, sharey=True)
for r, st in enumerate(STEPS):
    for c, (gas_pre, pp_pre, label) in enumerate(CASES):
        ax = axes[r, c]
        with h5py.File(f"output/{gas_pre}_2048x512_{st:06d}.h5") as f:
            vel = f["velocity"][0]
            tt  = f["temperature_tr"][0]
        mach = np.linalg.norm(vel, axis=2) / np.sqrt(np.maximum(1.4*296.8*tt, 1.0))
        with h5py.File(f"output/{pp_pre}_{st:06d}.h5") as f:
            co = f["coords"][:] * 1e3
            v  = np.linalg.norm(f["velocity"][:], axis=1)
        im = ax.imshow(mach, origin='lower', cmap='turbo',
                       extent=[0, 204.8, 0, 51.2], vmin=0, vmax=3.5,
                       aspect='auto')
        ax.scatter(co[:,0], co[:,1], c=v, cmap='plasma', s=6,
                   vmin=0, vmax=120, edgecolors='k', linewidths=0.15)
        ax.set_xlim(30, 204.8); ax.set_ylim(0, 51.2); ax.set_aspect('equal')
        ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')
        ax.set_title(f'{label}  step {st}  (mean |v| = {v.mean():.0f} m/s)',
                     fontsize=11)
        fig.colorbar(im, ax=ax, label='Mach', shrink=0.8)
fig.savefig('analysis/dust10k_fb10_compare.png', dpi=170)
print('wrote analysis/dust10k_fb10_compare.png')
