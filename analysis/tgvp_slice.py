"""z=0 slice cloud plot through the 4 particles of the TGV+particles run.

Reads the newest tgvp_XXXXXXX.h5 in DIR (default output/), spectral
low-pass |k|<=12 k0, draws |u| colour map + in-plane quiver + particle
outlines at their positions reconstructed by integrating the printed
v(t) in tgvp.log (c= has only 4 decimals, ~0.1 mm quantisation).

Usage: tgvp_slice.py [dir] [logfile]
"""
import numpy as np, h5py, glob, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

DIR = sys.argv[1] if len(sys.argv) > 1 else "output"
LOG = sys.argv[2] if len(sys.argv) > 2 else f"{DIR}/tgvp.log"
L, N = 1e-4, 256
DX = 2*np.pi*L/N
K0 = 1.0/L
LV = L/277.0
KCUT = 12.0

kz = np.fft.fftfreq(N)*N
KZ, KY, KX = np.meshgrid(kz, kz, kz, indexing="ij")
KEEP = (KX**2 + KY**2 + KZ**2) <= KCUT**2

def lowpass(u):
    out = np.empty_like(u)
    for c in range(3):
        uk = np.fft.fftn(u[..., c]); uk[~KEEP] = 0
        out[..., c] = np.fft.ifftn(uk).real
    return out

fn = sorted(glob.glob(f"{DIR}/tgvp_*.h5"),
            key=lambda f: int(re.search(r"(\d+)", f).group(1)))[-1]
step = int(re.search(r"(\d+)", fn).group(1))
tstar = step*1e-9/LV
with h5py.File(fn) as f:
    u = f["velocity"][:].astype(np.float64)
uf = lowpass(u)
iz = N//2 - 1                       # cell centre closest to z = 0
sl = uf[iz]                          # (ny, nx, 3)
umag = np.sqrt(np.sum(sl**2, axis=-1))

# reconstruct particle positions by trapezoid-integrating v(t) from the
# log (the printed c= is quantised to 0.1 mm)
X0MM = np.pi*L/2*1e3
x0 = {0: [-X0MM, -X0MM], 1: [X0MM, -X0MM],
      2: [-X0MM,  X0MM], 3: [X0MM,  X0MM]}
vrec = {}; step_log = 0
for line in open(LOG):
    sm = re.search(r"step\s+(\d+)", line)
    if sm:
        step_log = int(sm.group(1))
    m = re.search(r"body(\d+).*v=\(([^)]*)\)", line)
    if m and int(m.group(1)) < 4:
        vrec.setdefault(step_log, {})[int(m.group(1))] = \
            [float(v) for v in m.group(2).split()]
bodies = {}
for b in x0:
    tt = np.array(sorted(s for s in vrec if b in vrec[s] and s <= step),
                  float)
    if len(tt) < 2:
        bodies[b] = list(x0[b]) + [0.0]
        continue
    vv = np.array([vrec[int(s)][b] for s in tt])
    dx = np.cumsum(0.5*(vv[1:] + vv[:-1]) * np.diff(tt)[:, None] * 1e-9,
                   axis=0)[-1] * 1e3
    bodies[b] = [x0[b][0] + dx[0], x0[b][1] + dx[1], dx[2]]

xs = (np.arange(N)+0.5)*DX*1e3 - np.pi*L*1e3   # mm
fig, ax = plt.subplots(figsize=(7.5, 6.8))
pcm = ax.pcolormesh(xs, xs, umag.T, cmap="turbo", shading="auto")
fig.colorbar(pcm, ax=ax, label="|u| [m/s]")
st = 10
Xq, Yq = np.meshgrid(xs[::st], xs[::st], indexing="xy")
ax.quiver(Xq, Yq, sl[::st, ::st, 0].T, sl[::st, ::st, 1].T,
          color="k", alpha=0.55, scale=None, scale_units="xy",
          width=0.0018)
for b, c in bodies.items():
    ax.add_patch(Circle((c[0], c[1]), 0.030, fill=True,
                        facecolor="0.15", edgecolor="k", lw=1.2, zorder=5))
    ax.annotate(f"p{b}", (c[0], c[1]), color="w", ha="center",
                va="center", fontsize=8, zorder=6)
ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
ax.set_title(f"TGV+particles z=0 slice  |u| filtered k<=12k0   "
             f"t*={tstar:.1f} (step {step})")
ax.set_aspect("equal")
fig.tight_layout()
out = "analysis/tgvp_slice_%07d.png" % step
fig.savefig(out, dpi=160)
print("saved", out)
