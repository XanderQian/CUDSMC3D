"""Energy spectra E(k) for the Ma=0.9 TGV+particles run (tgvp frames).

Same convention as analysis/fig1_spectrum.py: E(k) = 0.5*sum_shell|u_hat|^2
/N^6, shell-integrated and divided by k0 so the plot is per unit
wavenumber (matches McMullen PRL 2022 Fig.1a axes).
"""
import numpy as np, h5py, glob, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1] if len(sys.argv) > 1 else "output"
L, N = 1e-4, 256
K0 = 1.0 / L
LV = L / 277.0
kint = np.fft.fftfreq(N) * N          # integer wavenumber bins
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
    return E * K0                      # -> per rad/m

fig, ax = plt.subplots(figsize=(7.2, 5.4))
files = sorted(glob.glob(f"{d}/tgvp_*.h5"),
               key=lambda f: int(re.search(r"tgvp_(\d+)", f).group(1)))
rows = []
for fn in files:
    step = int(re.search(r"tgvp_(\d+)", fn).group(1))
    with h5py.File(fn) as f:
        u = f["velocity"][:].astype(np.float64)
    E = spectrum(u)
    tstar = step * 1e-9 / LV
    ax.loglog(np.arange(E.size) * K0, E + 1e-30, lw=1.1,
              label=f"t*={tstar:.1f}")
    rows.append((step, E))
    print(f"{fn}: t*={tstar:.2f}  Epeak={E.max():.3e}")

# -5/3 inertial-range reference, anchored on the t*=5.0 curve at
# k = 3e4 rad/m (just past the forcing peak)
_, Eref = rows[2]
kk = np.array([2e4, 3e5])
C = Eref[int(round(3e4 / K0))]
ax.loglog(kk, C * (kk / 3e4)**(-5.0/3.0), "k--", lw=1.4,
          label=r"$k^{-5/3}$")

ax.set_xlabel(r"$k$ [rad/m]")
ax.set_ylabel(r"$E(k)$ [m$^3$/s$^2$]")
ax.set_title("Ma=0.9 TGV + 4 resolved grains (Re~1500, Kn=9.7e-4)")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
fig.savefig("analysis/tgvp_spectrum.png", dpi=160)
np.savez("analysis/tgvp_spectrum.npz",
         k0=K0, steps=[r[0] for r in rows],
         E=np.array([r[1] for r in rows]))
print("saved analysis/tgvp_spectrum.png / .npz")
