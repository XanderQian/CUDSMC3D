#!/usr/bin/env python3
"""3-D ellipsoid Ma5, octree AMR (64^3 root, max_level 3), 4 ranks — step 12000.

Fig 1 (fields): leaf-resolved mid-plane slices — xy & xz number density,
xy Mach, xy AMR level.
Fig 2 (rank map): xy / xz mid-slices coloured by owning MPI rank +
subsampled 3-D leaf-centre scatter.
"""
import glob
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch
from matplotlib.lines import Line2D

STEP = 12000
L = 51.2            # mm, cube edge
CX, CY, CZ = 15.0, 25.6, 25.6
A, B, C = 5.0, 2.5, 2.5   # ellipsoid semi-axes [mm]

los, dxs, lvls, nds, tts, vels, rks = [], [], [], [], [], [], []
for fn in sorted(glob.glob(f"output/ellipsoid_amr_64x64x64_rank*_{STEP:06d}.h5")):
    with h5py.File(fn) as f:
        r = int(f["amr_rank"][0])
        los.append(f["amr_lo"][:] * 1e3); dxs.append(f["amr_dx"][:] * 1e3)
        lvls.append(f["amr_level"][:]);   nds.append(f["amr_number_density"][:])
        tts.append(f["amr_temperature_tr"][:]); vels.append(f["amr_velocity"][:])
        rks.append(np.full(len(f["amr_level"]), r))
lo  = np.concatenate(los);  dx  = np.concatenate(dxs)
lvl = np.concatenate(lvls); nd  = np.concatenate(nds)
tt  = np.concatenate(tts);  vel = np.concatenate(vels)
rk  = np.concatenate(rks)
npr = [int((rk == r).sum()) for r in range(4)]

u_mag = np.linalg.norm(vel, axis=1)
mach  = np.where(tt > 1.0, u_mag / np.sqrt(np.maximum(1.4*296.8*tt, 1.0)), 0.0)

# --- slice rasteriser: leaves straddling plane normal to axis `ax` at coord c0
def slice_grid(vals, ax, c0, res=1024):
    g = np.zeros((res, res))
    d1, d2 = [d for d in range(3) if d != ax]          # in-plane axes
    sel = (lo[:, ax] < c0) & (lo[:, ax] + dx[:, ax] > c0)
    dmin = L / res
    i0a = np.clip(np.rint(lo[sel, d1]/dmin).astype(int), 0, res)
    i1a = np.clip(np.rint((lo[sel, d1]+dx[sel, d1])/dmin).astype(int), 0, res)
    i0b = np.clip(np.rint(lo[sel, d2]/dmin).astype(int), 0, res)
    i1b = np.clip(np.rint((lo[sel, d2]+dx[sel, d2])/dmin).astype(int), 0, res)
    vv  = vals[sel]
    for i in range(len(vv)):
        g[i0b[i]:i1b[i], i0a[i]:i1a[i]] = vv[i]
    return g

def body_outline(ax, plane):
    # plane 'xy' (z=CZ) or 'xz' (y=CY): ellipsoid cross-section is an ellipse
    if plane == 'xy':
        s = max(1e-12, 1 - ((CZ-CZ)/C)**2) ** .5
        e = Ellipse((CX, CY), 2*A*s, 2*B*s, fill=False, ec='k', lw=1.4)
    else:
        s = max(1e-12, 1 - ((CY-CY)/B)**2) ** .5
        e = Ellipse((CX, CZ), 2*A*s, 2*C*s, fill=False, ec='k', lw=1.4)
    ax.add_patch(e)

# ================= Fig 1 : mid-plane field slices ============================
g_nd_xy   = slice_grid(nd, 2, CZ)
g_nd_xz   = slice_grid(nd, 1, 25.9)
g_mach_xy = slice_grid(mach, 2, CZ)
g_lvl_xy  = slice_grid(lvl.astype(np.float32), 2, CZ)

fig, axes = plt.subplots(2, 2, figsize=(13, 11.5), constrained_layout=True)
ext = [0, L, 0, L]
im = axes[0,0].imshow(g_nd_xy/1e22, origin='lower', extent=ext,
                      cmap='turbo', vmin=0, vmax=6)
axes[0,0].set_title('(a) $n_d$ [$10^{22}\\,\\mathrm{m^{-3}}$], xy slice z=25.6 mm')
fig.colorbar(im, ax=axes[0,0], shrink=0.85)
im = axes[0,1].imshow(g_nd_xz/1e22, origin='lower', extent=ext,
                      cmap='turbo', vmin=0, vmax=6)
axes[0,1].set_title('(b) $n_d$ [$10^{22}\\,\\mathrm{m^{-3}}$], xz slice y=25.9 mm')
fig.colorbar(im, ax=axes[0,1], shrink=0.85)
im = axes[1,0].imshow(g_mach_xy, origin='lower', extent=ext,
                      cmap='viridis', vmin=0, vmax=5)
axes[1,0].set_title('(c) Mach, xy slice')
fig.colorbar(im, ax=axes[1,0], shrink=0.85)
im = axes[1,1].imshow(g_lvl_xy, origin='lower', extent=ext,
                      cmap='cividis', vmin=0, vmax=3)
axes[1,1].set_title('(d) octree level, xy slice (max_level=3)')
fig.colorbar(im, ax=axes[1,1], shrink=0.85)
body_outline(axes[0,0], 'xy'); body_outline(axes[0,1], 'xz')
body_outline(axes[1,0], 'xy'); body_outline(axes[1,1], 'xy')
for ax in axes.flat:
    ax.set_xlim(0, L); ax.set_ylim(0, L)
    ax.set_xlabel('x [mm]'); ax.set_ylabel('y/z [mm]')
fig.suptitle('Ma5 ellipsoid  64³ root + octree AMR (ml=3)  |  4 ranks  |  step 12000')
fig.savefig('analysis/ellipsoid_amr_64_fields.png', dpi=160)

# ================= Fig 2 : rank ownership ====================================
g_rk_xy = slice_grid(rk.astype(np.float32) + 1, 2, CZ)
g_rk_xz = slice_grid(rk.astype(np.float32) + 1, 1, 25.9)

fig = plt.figure(figsize=(15, 5.6), constrained_layout=True)
axm = fig.add_subplot(131); axz = fig.add_subplot(132)
ax3 = fig.add_subplot(133, projection='3d')
import matplotlib.colors as mcolors
pcolors = ['#4c78a8','#f58518','#54a24b','#e45756']
cmap = mcolors.ListedColormap(pcolors); colors = pcolors

for ax, g, ttl, pl in [(axm, g_rk_xy, '(a) xy slice z=25.6 mm', 'xy'),
                       (axz, g_rk_xz, '(b) xz slice y=25.9 mm', 'xz')]:
    ax.imshow(g, origin='lower', extent=ext, cmap=cmap,
              vmin=0.5, vmax=4.5, interpolation='nearest')
    ax.axvline(32*0.8, color='k', ls='--', lw=1.4)
    ax.axhline(32*0.8, color='k', ls='--', lw=1.4)
    body_outline(ax, pl)
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_title(ttl)
    ax.set_xlabel('x [mm]'); ax.set_ylabel(('y' if pl=='xy' else 'z') + ' [mm]')

# 3-D subsample of leaf centres coloured by rank
sub = np.random.default_rng(0).choice(len(lo), 12000, replace=False)
c  = lo[sub] + 0.5*dx[sub]
sc = ax3.scatter(c[:,0], c[:,1], c[:,2], c=rk[sub], cmap=cmap,
                 vmin=-0.5, vmax=3.5, s=1.5, alpha=0.5)
ax3.set_xlabel('x'); ax3.set_ylabel('y'); ax3.set_zlabel('z [mm]')
ax3.set_title('(c) leaf centres (subsampled)')
ax3.view_init(elev=22, azim=-55)
handles = [Patch(fc=colors[r], alpha=0.6,
                 label=f'rank {r} ({npr[r]})') for r in range(4)]
handles.append(Line2D([0],[0], color='k', ls='--', lw=1.4,
                      label='rank boundary'))
axz.legend(handles=handles, loc='lower right', fontsize=8, framealpha=0.9)
fig.suptitle(f'MPI rank ownership — step {STEP}, leaves/rank: '
             + ' / '.join(map(str, npr)))
fig.savefig('analysis/ellipsoid_amr_64_rankmap.png', dpi=150)
print('leaves/rank:', npr, 'total:', sum(npr))
print('wrote ellipsoid_amr_64_fields.png / ellipsoid_amr_64_rankmap.png')
