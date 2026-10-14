"""3-D Q-criterion iso-surface animation of the McMullen TGV run.

For every tgvm_XXXXXXX.h5 frame:
  - spectral low-pass |k| <= 12 k0 on the cell-mean velocity
  - Q = 0.5 (|Omega|^2 - |S|^2), |omega| on the filtered field
  - marching-cubes iso-surface at a FIXED absolute level
    (0.12 * Qmax of the first frame) -> decay shows as shrinking surfaces
  - surface colored by filtered |vorticity|
Frames -> tgv_qcrit.gif (PIL).
"""
import numpy as np, h5py, glob, re, io
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes
from scipy.ndimage import map_coordinates
from PIL import Image

L = 1e-4
DX = 2*np.pi*L/256
K0 = 1.0/L
KCUT = 12.0
LV = L/92.35
ax_map = {"x":2, "y":1, "z":0}

kz = np.fft.fftfreq(256)*256
KZ, KY, KX = np.meshgrid(kz, kz, kz, indexing="ij")
KEEP = (KX**2 + KY**2 + KZ**2) <= KCUT**2

def grad(u_c, ax):
    return (np.roll(u_c, -1, ax_map[ax]) - np.roll(u_c, 1, ax_map[ax]))/(2*DX)

def q_and_vort(u):
    D = np.zeros(u.shape[:3] + (3, 3))
    for i in range(3):
        for j, a in enumerate(("x", "y", "z")):
            D[..., i, j] = grad(u[..., i], a)
    S = 0.5*(D + D.transpose(0, 1, 2, 4, 3))
    O = 0.5*(D - D.transpose(0, 1, 2, 4, 3))
    Q = 0.5*(np.sum(O*O, axis=(3, 4)) - np.sum(S*S, axis=(3, 4)))
    wx = D[..., 2, 1] - D[..., 1, 2]
    wy = D[..., 0, 2] - D[..., 2, 0]
    wz = D[..., 1, 0] - D[..., 0, 1]
    return Q, np.sqrt(wx*wx + wy*wy + wz*wz)

def lowpass(u):
    out = np.empty_like(u)
    for c in range(3):
        uk = np.fft.fftn(u[..., c]); uk[~KEEP] = 0
        out[..., c] = np.fft.ifftn(uk).real
    return out

frames = sorted(glob.glob("tgvm_*.h5"),
                key=lambda f: int(re.search(r"(\d+)", f).group(1)))
imgs = []
iso = None
B = np.pi*L*1e3
for fn in frames:
    step = int(re.search(r"(\d+)", fn).group(1))
    tstar = step*1e-9/LV
    with h5py.File(fn) as f:
        u = f["velocity"][:].astype(np.float64)
    Q, wm = q_and_vort(lowpass(u))
    if iso is None:
        iso = 0.10 * Q.max()                     # fixed level -> decay visible, late frames sparse
        print("iso Q = %.3e  (frame0 Qmax %.3e)" % (iso, Q.max()))
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    if Q.max() > iso:
        verts, faces, _, _ = marching_cubes(Q, level=iso)
        xyz = verts[:, ::-1]*DX*1e3 - np.pi*L*1e3
        wv = map_coordinates(wm, verts.T, order=1, mode="wrap")
        ax.plot_trisurf(xyz[:, 0], xyz[:, 1], xyz[:, 2], triangles=faces,
                        cmap="plasma", vmin=np.percentile(wv, 10),
                        vmax=np.percentile(wv, 99), array=wv, shade=True)
        nsurf = len(verts)
    else:
        nsurf = 0
    ax.set(xlim=(-B, B), ylim=(-B, B), zlim=(-B, B),
           xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]")
    ax.view_init(elev=18, azim=-60 + 3*len(imgs))
    ax.set_title("Q-criterion iso (fixed %.1e), colored by |omega|  "
                 "t* = %.1f  (step %d)" % (iso, tstar, step))
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110)
    plt.close(fig); buf.seek(0)
    imgs.append(Image.open(buf).convert("RGB").copy())
    print("step %d: Qmax=%.3e  verts=%d" % (step, Q.max(), nsurf), flush=True)

imgs[0].save("tgv_qcrit.gif", save_all=True, append_images=imgs[1:],
             duration=500, loop=0)
print("saved tgv_qcrit.gif  (%d frames)" % len(imgs))
