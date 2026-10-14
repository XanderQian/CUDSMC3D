import numpy as np, h5py, glob, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes
from scipy.ndimage import map_coordinates

dx = 2e-4
ax_map = {"x": 2, "y": 1, "z": 0}          # array axes (z,y,x) -> spatial (x,y,z)

def grad(u_c, ax):                          # periodic central difference
    return (np.roll(u_c, -1, ax_map[ax]) - np.roll(u_c, 1, ax_map[ax])) / (2*dx)

def qcrit_and_vort(u):                      # u: (z,y,x,3), comps (ux,uy,uz)
    comps = ["x", "y", "z"]
    D = np.zeros(u.shape[:3] + (3, 3))      # D[i,j] = du_i/dx_j
    for i in range(3):
        for j, a in enumerate(comps):
            D[..., i, j] = grad(u[..., i], a)
    S = 0.5 * (D + D.transpose(0, 1, 2, 4, 3))
    O = 0.5 * (D - D.transpose(0, 1, 2, 4, 3))
    Q = 0.5 * (np.sum(O*O, axis=(3, 4)) - np.sum(S*S, axis=(3, 4)))
    wx = D[..., 2, 1] - D[..., 1, 2]        # dw/dy - dv/dz
    wy = D[..., 0, 2] - D[..., 2, 0]        # du/dz - dw/dx
    wz = D[..., 1, 0] - D[..., 0, 1]        # dv/dx - du/dy
    return Q, np.sqrt(wx*wx + wy*wy + wz*wz)

def render(Q, wm, step, iso_frac=0.10):
    qmax, iso = Q.max(), iso_frac * Q.max()
    verts, faces, _, _ = marching_cubes(Q, level=iso)
    xyz = verts[:, ::-1] * dx * 1e3         # (z,y,x) idx -> (x,y,z) mm
    wv = map_coordinates(wm, verts.T, order=1, mode="wrap")
    fig = plt.figure(figsize=(12, 5))
    for k, (elev, azim) in enumerate([(20, -60), (90, -90)]):
        ax = fig.add_subplot(1, 2, k+1, projection="3d")
        tri = ax.plot_trisurf(xyz[:, 0], xyz[:, 1], xyz[:, 2],
                              triangles=faces, cmap="viridis",
                              vmin=0, vmax=np.percentile(wv, 98),
                              array=wv, shade=True)
        ax.set(xlim=(0, 25.6), ylim=(0, 25.6), zlim=(0, 25.6),
               xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title("iso Q = %.2e (%.0f%% of Qmax)" % (iso, iso_frac*100), fontsize=9)
    fig.suptitle("TGV Q-criterion iso-surface colored by |vorticity| [1/s]  "
                 "t=%.0f us (step %d)" % (step*2e-7*1e6, step))
    fig.tight_layout()
    fn = "tgv3d_qcrit_%07d.png" % step
    fig.savefig(fn, dpi=150); plt.close(fig)
    print("step %d: Qmax=%.3e iso=%.3e verts=%d -> %s" % (step, qmax, iso, len(verts), fn))

def lowpass(u, kcut):
    """Spectral sharp filter: keep |k| <= kcut (fundamental units)."""
    N = u.shape[0]
    kz = np.fft.fftfreq(N)*N; ky = np.fft.fftfreq(N)*N; kx = np.fft.fftfreq(N)*N
    KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing="ij")
    keep = (KX**2 + KY**2 + KZ**2) <= kcut**2
    out = np.empty_like(u)
    for c in range(3):
        uk = np.fft.fftn(u[..., c]); uk[~keep] = 0
        out[..., c] = np.fft.ifftn(uk).real
    return out

KCUT = 8                                  # keep |k| <= 8 k0 (IC mode at sqrt(3) k0)
for fn in sorted(glob.glob("tgv3d_*.h5")):
    step = int(re.search(r"tgv3d_(\d+)", fn).group(1))
    with h5py.File(fn, "a") as f:
        u = f["velocity"][:].astype(np.float64)
        uf = lowpass(u, KCUT)
        Q, wm = qcrit_and_vort(u)
        Qf, wmf = qcrit_and_vort(uf)
        for name, arr in (("Q_criterion", Q), ("vorticity", wm),
                          ("Q_filt", Qf), ("vort_filt", wmf)):
            if name in f:
                del f[name]
            f.create_dataset(name, data=arr)
        xd = open(fn.replace(".h5", ".xdmf")).read()
        xd = re.sub(r'<Attribute Name="(Q_criterion|vorticity|Q_filt|vort_filt)".*?</Attribute>\n?',
                    "", xd, flags=re.S)
        ins = "".join(
            '<Attribute Name="%s" AttributeType="Scalar" Center="Cell">\n'
            '<DataItem Format="HDF" Dimensions="128 128 128">%s:%s</DataItem>\n'
            '</Attribute>\n' % (n, fn, n)
            for n in ("Q_criterion", "vorticity", "Q_filt", "vort_filt"))
        open(fn.replace(".h5", ".xdmf"), "w").write(xd.replace("</Grid>", ins + "</Grid>"))
    if step in (500, 2000):
        render(Qf, wmf, step)
print("done")
