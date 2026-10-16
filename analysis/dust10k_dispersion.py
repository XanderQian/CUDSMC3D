#!/usr/bin/env python3
"""Shock-dispersed 10k point-particle cloud, 2048x512 Ma3 channel.
Gas number_density underlay + grain scatter coloured by |v|."""
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = [5000, 15000, 25000, 30000]
fig, axes = plt.subplots(4, 1, figsize=(14, 11), constrained_layout=True)
sc = None
for ax, st in zip(axes, STEPS):
    with h5py.File(f"output/dust10k_2048x512_{st:06d}.h5") as f:
        nd = f["number_density"][0]               # (ny, nx)
    with h5py.File(f"output/dust10k_pp_{st:06d}.h5") as f:
        c  = f["coords"][:] * 1e3                 # mm
        v  = np.linalg.norm(f["velocity"][:], axis=1)
    ax.imshow(nd / 1e22, origin='lower', cmap='Greys',
              extent=[0, 204.8, 0, 51.2], vmin=0, vmax=4.0,
              aspect='auto')
    sc = ax.scatter(c[:,0], c[:,1], c=v, cmap='plasma', s=3,
                    vmin=0, vmax=120, linewidths=0)
    ax.set_xlim(0, 204.8); ax.set_ylim(0, 51.2)
    ax.set_aspect('equal')
    ax.set_ylabel(f'step {st} (t={st*1e-8*1e3:.2f} ms)\ny [mm]')
    ax.set_xlabel('x [mm]')
fig.colorbar(sc, ax=axes, label='grain |v| [m/s]', shrink=0.6,
             location='right', aspect=40)
fig.suptitle('Ma3 channel, 10k grains (d=2 um) — gas $n_d$ [$10^{22}$ m$^{-3}$] + cloud dispersion')
fig.savefig('analysis/dust10k_dispersion.png', dpi=160)
print('done')
