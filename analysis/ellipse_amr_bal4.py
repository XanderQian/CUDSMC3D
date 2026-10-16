#!/usr/bin/env python3
"""4-rank Ma5 ellipse AMR + Phase-A load balance @ step 4000.

Fig 1 (fields): leaf-resolved number density / Mach / T_tr / AMR level
rasterised onto the 1024x1024 finest-equivalent grid.

Fig 2 (rank map): every leaf rectangle coloured by its owning MPI rank,
with the non-uniform axis cuts (x=31, y=32 cells) drawn as dashed lines —
direct visual proof of the repartitioned product topology.
"""
import glob
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, Patch
from matplotlib.lines import Line2D

STEP = 4000
PAT  = f"output/ellipse_amr_balance_rank*_{STEP:06d}.h5"

# --- gather per-rank leaf arrays ---------------------------------------------
los, dxs, lvls, nds, tts, vels, rks = [], [], [], [], [], [], []
slabs = []
for fn in sorted(glob.glob(PAT)):
    with h5py.File(fn) as f:
        rk = int(f["amr_rank"][0])
        slabs.append((rk, f["amr_slab"][:]))
        los.append(f["amr_lo"][:] * 1e3)          # mm
        dxs.append(f["amr_dx"][:] * 1e3)
        lvls.append(f["amr_level"][:])
        nds.append(f["amr_number_density"][:])
        tts.append(f["amr_temperature_tr"][:])
        vels.append(f["amr_velocity"][:])
        rks.append(np.full(len(f["amr_level"]), rk))
lo  = np.concatenate(los);  dx  = np.concatenate(dxs)
lvl = np.concatenate(lvls); nd  = np.concatenate(nds)
tt  = np.concatenate(tts);  vel = np.concatenate(vels)
rk  = np.concatenate(rks)
n_per_rank = [int((rk == r).sum()) for r in range(4)]

u_mag = np.linalg.norm(vel, axis=1)
a_snd = np.sqrt(np.maximum(1.4 * 296.8 * tt, 1.0))
mach  = np.where(tt > 1.0, u_mag / a_snd, 0.0)

# --- rasterise onto 1024x1024 (finest level = 0.05 mm) ------------------------
L = 51.2; NX = NY = 1024; dmin = L / NX
def raster(vals, dtype=np.float64):
    g = np.zeros((NY, NX), dtype=dtype)
    for i in range(len(vals)):
        ix0 = int(np.clip(np.rint(lo[i,0]/dmin),        0, NX))
        ix1 = int(np.clip(np.rint((lo[i,0]+dx[i,0])/dmin), 0, NX))
        iy0 = int(np.clip(np.rint(lo[i,1]/dmin),        0, NY))
        iy1 = int(np.clip(np.rint((lo[i,1]+dx[i,1])/dmin), 0, NY))
        g[iy0:iy1, ix0:ix1] = vals[i]
    return g

g_nd   = raster(nd)
g_mach = raster(mach)
g_tt   = raster(tt)
g_lvl  = raster(lvl, np.float32)
g_rk   = raster(rk.astype(np.float32) + 1.0, np.float32)   # 0 = empty (body)

def draw_body(ax):
    ax.add_patch(Ellipse((15.0, 25.6), 2*5.0, 2*2.5,
                         fill=False, ec='k', lw=1.2))
    ax.set_xlim(0, L); ax.set_ylim(0, L)
    ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')

# ================= Fig 1 : fields ============================================
fig, axes = plt.subplots(2, 2, figsize=(13, 11.5), constrained_layout=True)
ext = [0, L, 0, L]

im = axes[0,0].imshow(g_nd/1e22, origin='lower', extent=ext,
                      cmap='turbo', vmin=0, vmax=6)
axes[0,0].set_title('(a) number density $n_d$  [$10^{22}\\,\\mathrm{m^{-3}}$]')
fig.colorbar(im, ax=axes[0,0], shrink=0.85)

im = axes[0,1].imshow(g_mach, origin='lower', extent=ext,
                      cmap='viridis', vmin=0, vmax=5)
axes[0,1].set_title('(b) local Mach number')
fig.colorbar(im, ax=axes[0,1], shrink=0.85)

im = axes[1,0].imshow(g_tt, origin='lower', extent=ext,
                      cmap='inferno', vmin=0, vmax=3000)
axes[1,0].set_title('(c) translational temperature $T_{tr}$ [K]')
fig.colorbar(im, ax=axes[1,0], shrink=0.85)

im = axes[1,1].imshow(g_lvl, origin='lower', extent=ext,
                      cmap='cividis', vmin=0, vmax=4)
axes[1,1].set_title('(d) AMR refinement level (root=0, max=4)')
fig.colorbar(im, ax=axes[1,1], shrink=0.85)

for ax in axes.flat: draw_body(ax)
fig.suptitle('Ma5 ellipse  64×64 root + quadtree AMR  |  4 ranks + Phase-A balance  |  step 4000')
fig.savefig('analysis/ellipse_amr_bal4_fields.png', dpi=160)

# ================= Fig 2 : rank ownership map ================================
fig, (axm, axz) = plt.subplots(1, 2, figsize=(14, 6.6),
                             gridspec_kw={'width_ratios':[1.15,1]},
                             constrained_layout=True)

cmap = plt.get_cmap('Set2')
colors = [cmap(r) for r in range(4)]
im = axm.imshow(g_rk, origin='lower', extent=ext, cmap='Set2',
                vmin=0.5, vmax=4.5, interpolation='nearest')
# rank-boundary cut lines (final cuts x={0,31,64}, y={0,32,64} @ dx=0.8mm)
axm.axvline(31*0.8, color='k', ls='--', lw=1.6)
axm.axhline(32*0.8, color='k', ls='--', lw=1.6)
axm.add_patch(Ellipse((15.0, 25.6), 2*5.0, 2*2.5, fill=False, ec='k', lw=1.2))
axm.set_xlim(0, L); axm.set_ylim(0, L)
axm.set_xlabel('x [mm]'); axm.set_ylabel('y [mm]')
axm.set_title('(a) leaf-level MPI rank ownership\n'
              'cuts x={0,31,64}, y={0,32,64} (cells)')
# rank labels inside each quadrant
axm.text(12,  8, 'rank 0', fontsize=13, weight='bold', color='#222')
axm.text(12, 44, 'rank 1', fontsize=13, weight='bold', color='#222')
axm.text(44,  8, 'rank 2', fontsize=13, weight='bold', color='#222')
axm.text(44, 44, 'rank 3', fontsize=13, weight='bold', color='#222')

# zoom: leaves + edges around the body / bow shock
for i in range(len(rk)):
    if lo[i,0] < 3 or lo[i,0] > 40 or lo[i,1] < 8 or lo[i,1] > 43:
        continue
    axz.add_patch(Rectangle((lo[i,0], lo[i,1]), dx[i,0], dx[i,1],
                            fill=True, fc=colors[int(rk[i])], alpha=0.55,
                            ec='k', lw=0.15))
axz.axvline(31*0.8, color='k', ls='--', lw=1.8)
axz.axhline(32*0.8, color='k', ls='--', lw=1.8)
axz.add_patch(Ellipse((15.0, 25.6), 2*5.0, 2*2.5, fill=False, ec='r', lw=1.8))
axz.set_xlim(3, 40); axz.set_ylim(8, 43)
axz.set_xlabel('x [mm]'); axz.set_ylabel('y [mm]')
axz.set_title('(b) zoom: quadtree leaves coloured by owner rank')

handles = [Patch(fc=colors[r], alpha=0.55,
                 label=f'rank {r}  ({n_per_rank[r]} leaves)') for r in range(4)]
handles.append(Line2D([0],[0], color='k', ls='--', lw=1.6, label='rank boundary'))
axz.legend(handles=handles, loc='upper left', fontsize=9, framealpha=0.9)

fig.suptitle(f'MPI rank ownership — step {STEP}   leaves per rank: '
             + ' / '.join(map(str, n_per_rank))
             + f'   (total {sum(n_per_rank)})')
fig.savefig('analysis/ellipse_amr_bal4_rankmap.png', dpi=160)
print('leaves/rank:', n_per_rank, ' total:', sum(n_per_rank))
print('wrote analysis/ellipse_amr_bal4_fields.png, analysis/ellipse_amr_bal4_rankmap.png')
