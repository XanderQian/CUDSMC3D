"""Particle trajectories from tgvp.log body lines.

The printed c= has only 4 decimals (~0.1 mm) which quantises the ~20 um
drift to zero, so trajectories are RECONSTRUCTED by integrating the
printed v(t) from the known seed positions (+-pi*L/2, +-pi*L/2, 0).

Top-left: x-y trajectories (square=start, star=end).
Top-right: |v_p|(t). Bottom-left: |F_drag|(t). Bottom-right: |drift|(t).
"""
import numpy as np, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = sys.argv[1] if len(sys.argv) > 1 else "output/tgvp.log"
LMM = 0.1            # domain half-length [mm]  (L = 1e-4 m)
DT = 1e-9            # solver dt
X0 = {0: np.array([-np.pi*LMM/2, -np.pi*LMM/2, 0.0]),
      1: np.array([+np.pi*LMM/2, -np.pi*LMM/2, 0.0]),
      2: np.array([-np.pi*LMM/2, +np.pi*LMM/2, 0.0]),
      3: np.array([+np.pi*LMM/2, +np.pi*LMM/2, 0.0])}   # [mm]

# step -> body -> (c[3], v[3], F[3]); body lines carry no step number,
# they follow the enclosing "step N" diagnostic line.
data = {}
step = 0
for line in open(log):
    sm = re.search(r"step\s+(\d+)", line)
    if sm:
        step = int(sm.group(1))
    m = re.search(r"body(\d+)\s+F=\(([^)]*)\).*c=\(([^)]*)\)\s+"
                  r"v=\(([^)]*)\)", line)
    if not m:
        continue
    b = int(m.group(1))
    F = [float(v) for v in m.group(2).split()]
    c = [float(v) for v in m.group(3).split()]
    v = [float(v) for v in m.group(4).split()]
    data.setdefault(step, {})[b] = (c, v, F)

steps = sorted(data)
nb = sorted({b for d in data.values() for b in d})
col = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

# reconstruct positions by trapezoid-integrating the printed v(t);
# log cadence may vary, use actual step deltas.
pos = {}
for b in nb:
    tt = np.array([s for s in steps if b in data[s]], float)
    vv = np.array([data[s][b][1] for s in steps if b in data[s]])
    x = np.empty_like(vv); x[0] = X0[b]
    x[1:] = X0[b] + np.cumsum(
        0.5 * (vv[1:] + vv[:-1]) * np.diff(tt)[:, None] * DT * 1e3,
        axis=0)
    pos[b] = x                                # [mm]

fig, ax = plt.subplots(2, 2, figsize=(11, 9))

a = ax[0][0]
for b in nb:
    xy = pos[b] - pos[b][0]            # drift relative to seed point
    a.plot(xy[:, 0]*1e3, xy[:, 1]*1e3, "-o", ms=3, color=col[b % 4],
           label=f"p{b}", lw=1.2)
    a.plot(xy[0, 0]*1e3, xy[0, 1]*1e3, "s", color=col[b % 4],
           ms=9, mfc="none", mew=2)
    a.plot(xy[-1, 0]*1e3, xy[-1, 1]*1e3, "*", color=col[b % 4], ms=14)
a.set_xlabel("x - x0 [um]"); a.set_ylabel("y - y0 [um]")
a.set_title("particle trajectories, recentered\n"
            "(square=start, star=end; radius = 30 um)")
a.set_aspect("equal"); a.legend(fontsize=8)
a.grid(alpha=0.25)

a = ax[0][1]
for b in nb:
    t, vv = [], []
    for s in steps:
        if b in data[s]:
            t.append(s); vv.append(np.linalg.norm(data[s][b][1]))
    a.plot(np.array(t)*1e-9*1e6, np.array(vv)*100, "-o", ms=3,
           color=col[b % 4], label=f"p{b}")
a.set_xlabel("t [us]"); a.set_ylabel("|v_p| [cm/s]")
a.set_title("particle speed"); a.legend(fontsize=8); a.grid(alpha=0.25)

a = ax[1][0]
for b in nb:
    t, ff = [], []
    for s in steps:
        if b in data[s]:
            t.append(s); ff.append(np.linalg.norm(data[s][b][2]))
    a.plot(np.array(t)*1e-9*1e6, np.array(ff)*1e6, "-o", ms=3,
           color=col[b % 4], label=f"p{b}")
a.set_xlabel("t [us]"); a.set_ylabel("|F_drag| [uN]")
a.set_title("aerodynamic force on each grain"); a.grid(alpha=0.25)
a.legend(fontsize=8)

a = ax[1][1]
for b in nb:
    r = pos[b]
    rr = np.linalg.norm(r - r[0], axis=1)
    t = np.array([s for s in steps if b in data[s]]) * 1e-9 * 1e6
    a.plot(t, rr*1e3, "-o", ms=3, color=col[b % 4], label=f"p{b}")
a.set_xlabel("t [us]"); a.set_ylabel("|drift| [um]")
a.set_title("displacement from start (grain radius = 30 um)")
a.grid(alpha=0.25); a.legend(fontsize=8)

fig.tight_layout()
out = "analysis/tgvp_traj.png"
fig.savefig(out, dpi=160)
print("saved", out)
