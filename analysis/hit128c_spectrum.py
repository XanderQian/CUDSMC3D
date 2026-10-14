#!/usr/bin/env python3
"""Energy spectra E(k) for the forced-HIT hit128c run.

E(k) = 0.5*sum_shell|u_hat|^2/N^6, shell-integrated, divided by k0 so the
plot is per rad/m.  L = 25.6 mm, N = 128 -> k0 = 2 pi/L = 245.4 rad/m.
"""
import numpy as np, h5py, glob, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "output"
L, N = 0.0256, 128
K0 = 2.0 * np.pi / L                # rad/m
TAU_EDDY = 6.4e-5                   # s  (L_int ~ L/4 at u'~100 m/s)
kint = np.fft.fftfreq(N) * N
KX, KY, KZ = np.meshgrid(kint, kint, kint, indexing="ij")
KK = np.sqrt(KX**2 + KY**2 + KZ**2)

def spectrum(u):
    E = np.zeros(N // 2 + 1)
    uh = np.empty(u.shape, complex)
    for c in range(3):
        uh[..., c] = np.fft.fftn(u[..., c])
    ek = 0.5 * np.sum(np.abs(uh)**2, axis=-1) / N**6
    idx = np.round(KK).astype(int)
    for b in range(E.size):
        m = idx == b
        if m.any():
            E[b] = ek[m].sum()
    return E * K0                   # -> per rad/m

fig, ax = plt.subplots(figsize=(7.2, 5.4))
files = sorted(glob.glob(f"{d}/hit128c_*.h5"),
               key=lambda f: int(re.search(r"hit128c_(\d+)", f).group(1)))
rows = []
for fn in files:
    step = int(re.search(r"hit128c_(\d+)", fn).group(1))
    with h5py.File(fn) as f:
        u = f["velocity"][:].astype(np.float64)
    E = spectrum(u)
    tstar = step * 1e-8 / TAU_EDDY
    ax.loglog(np.arange(E.size) * K0, E + 1e-30, lw=1.2,
              label=f"t*={tstar:.1f}")
    rows.append((step, E))
    print(f"{fn}: t*={tstar:.2f}  Epeak={E.max():.3e}")

kk = np.logspace(2.6, 4.6, 50)
# -5/3 inertial-range reference anchored on the latest curve at 3k0
Eref = rows[-1][1]
C = Eref[3]
ax.loglog(kk, C * (kk / (3*K0))**(-5.0/3.0), "k--", lw=1.3,
          label=r"$k^{-5/3}$")
# k^2 equipartition (thermal-tail) guide anchored on the last bin
Cn = Eref[-3]
ax.loglog(kk, Cn * (kk / kk[-1])**2, "r:", lw=1.3, label=r"$k^{2}$ tail")

# forcing shell k/k0 in [1,2]
ax.axvspan(K0, 2*K0, color="gray", alpha=0.12)
ax.text(1.35*K0, ax.get_ylim()[0]*3, "forcing\nshell", fontsize=8,
        ha="center", color="0.35")

ax.set_xlabel(r"$k$ [rad/m]")
ax.set_ylabel(r"$E(k)$ [m$^3$/s$^2$]")
ax.set_title("forced HIT  $n_0$=5e22, Kn=0.004, 128$^3$ ppc50")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
fig.savefig("analysis/hit128c_spectrum.png", dpi=160)
np.savez("analysis/hit128c_spectrum.npz", k0=K0,
         steps=[r[0] for r in rows],
         E=np.array([r[1] for r in rows]))
print("saved analysis/hit128c_spectrum.png / .npz")
