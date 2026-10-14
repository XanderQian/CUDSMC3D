"""3-D vorticity-magnitude animation of the McMullen TGV run.

For every tgvm_XXXXXXX.h5 frame:
  - spectral low-pass |k| <= 12 k0 on the cell-mean velocity (removes the
    DSMC sampling noise floor so the coherent vortex field is visible)
  - |vorticity| = |curl u| on the filtered field
  - matplotlib 3-D scatter "cloud" of grid points above a FIXED absolute
    threshold (0.18 * max |omega| of the first frame) so the decay of the
    vortex array shows up as shrinking/fading structures
Frames are stacked into tgv_vort.gif (PIL).
"""
import numpy as np, h5py, glob, re, io
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

L = 1e-4
DX = 2*np.pi*L/256
K0 = 1.0/L
KCUT = 12.0                     # keep |k| <= 12 k0 (IC mode at sqrt(3))
LV = L/92.35
ax_map = {"x":2, "y":1, "z":0}

kz = np.fft.fftfreq(256)*256; ky = np.fft.fftfreq(256)*256; kx = np.fft.fftfreq(256)*256
KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing="ij")
KEEP = (KX**2 + KY**2 + KZ**2) <= KCUT**2

def grad(u_c, ax):
    return (np.roll(u_c, -1, ax_map[ax]) - np.roll(u_c, 1, ax_map[ax]))/(2*DX)

def vort_mag(u):
    w2 = np.zeros(u.shape[:3])
    # curl u: w_i = eps_ijk du_k/dx_j
    wx = grad(u[...,2], "y") - grad(u[...,1], "z")
    wy = grad(u[...,0], "z") - grad(u[...,2], "x")
    wz = grad(u[...,1], "x") - grad(u[...,0], "y")
    return np.sqrt(wx*wx + wy*wy + wz*wz)

def lowpass(u):
    out = np.empty_like(u)
    for c in range(3):
        uk = np.fft.fftn(u[..., c]); uk[~KEEP] = 0
        out[..., c] = np.fft.ifftn(uk).real
    return out

frames = sorted(glob.glob("tgvm_*.h5"),
                key=lambda f: int(re.search(r"(\d+)", f).group(1)))
imgs = []
thr = None
for fn in frames:
    step = int(re.search(r"(\d+)", fn).group(1))
    tstar = step*1e-9/LV
    with h5py.File(fn) as f:
        u = f["velocity"][:].astype(np.float64)
    wm = vort_mag(lowpass(u))
    if thr is None:
        thr = 0.18 * wm.max()
        print("threshold |omega| = %.3e 1/s  (max frame0 %.3e)" % (thr, wm.max()))
    mask = wm > thr
    idx = np.nonzero(mask)
    wv = wm[idx]
    # sub-sample to ~60k points for speed
    if len(wv) > 60000:
        sel = np.random.default_rng(1).choice(len(wv), 60000, replace=False)
        idx = tuple(a[sel] for a in idx); wv = wv[sel]
    fig = plt.figure(figsize=(7,6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter((idx[2]+0.5)*DX*1e3 - np.pi*L*1e3,
                    (idx[1]+0.5)*DX*1e3 - np.pi*L*1e3,
                    (idx[0]+0.5)*DX*1e3 - np.pi*L*1e3,
                    c=wv, cmap="inferno", s=1.5, alpha=0.35,
                    vmin=thr, vmax=4*thr)
    ax.set(xlim=(-np.pi*L*1e3, np.pi*L*1e3),
           ylim=(-np.pi*L*1e3, np.pi*L*1e3),
           zlim=(-np.pi*L*1e3, np.pi*L*1e3),
           xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]")
    ax.view_init(elev=18, azim=-60 + 3*len(imgs))   # slow orbit
    ax.set_title("TGV |vorticity| cloud (filtered, k<=12 k0)   "
                 "t* = %.1f  (step %d)" % (tstar, step))
    fig.colorbar(sc, ax=ax, shrink=0.6, label="|omega| [1/s]")
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110)
    plt.close(fig); buf.seek(0)
    imgs.append(Image.open(buf).convert("RGB").copy())
    print("frame step %d: |w|max=%.3e, npts=%d" % (step, wm.max(), len(wv)),
          flush=True)

imgs[0].save("tgv_vort.gif", save_all=True, append_images=imgs[1:],
             duration=500, loop=0)
print("saved tgv_vort.gif  (%d frames)" % len(imgs))
