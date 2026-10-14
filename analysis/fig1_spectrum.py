"""McMullen et al. PRL 128, 114501 Fig.1(a)-style plot.

MGD (DSMC, solid) vs NS (pseudo-spectral, dashed) kinetic-energy spectra for
the Re=500 Taylor-Green vortex at three dimensionless times, plus the
equilibrium thermal-fluctuation spectrum Eq.(1) at our simulation ratio F,
and the inferred crossover wave number.

Reads: tgvm_XXXXXXX.h5 (instantaneous velocity fields; sample_every=output
       => one sample per window => instantaneous snapshot as the paper uses)
       ns_tgv_spectra.npz (NS spectra + epsilon per snapshot)
Writes: fig1a_spectrum.png
"""
import numpy as np, h5py, glob, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

L, N, PPC = 1e-4, 256, 20
M_AR = 6.633e-26
T0, N0 = 273.0, 1.334e25
K0 = 1.0 / L                       # fundamental k [rad/m]
KB = 1.380649e-23
LV = L / 92.35                     # L/V [s]
DX = 2*np.pi*L / N
RHO0 = N0 * M_AR
FSIM = N0 * DX**3 / PPC            # simulation ratio (molecules per particle)

# --- pick the three MGD frames nearest the paper's t* = 4.6, 8.9, 16.4 ---
frames = {}
for fn in glob.glob("tgvm_*.h5"):
    s = int(re.search(r"tgvm_(\d+)", fn).group(1))
    frames[s * 1e-9 / LV] = (s, fn)
targets = [4.6, 8.9, 16.4]
pick = [min(frames, key=lambda t: abs(t - tt)) for tt in targets]

kz = np.fft.fftfreq(N)*N; ky = np.fft.fftfreq(N)*N; kx = np.fft.fftfreq(N)*N
KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing="ij")
kbin = np.round(np.sqrt(KX**2 + KY**2 + KZ**2)).astype(int)
shells = np.arange(1, kbin.max()+1)

def spectrum(u):
    """Shell-summed E(k); return per-unit-k [m^3/s^2]:  E_shell/k0."""
    E = np.zeros(kbin.max()+1)
    for c in range(3):
        uk = np.fft.fftn(u[..., c])
        np.add.at(E, kbin.ravel(), (0.5*np.abs(uk)**2/N**6).ravel())
    return E / K0

# --- NS spectra ----------------------------------------------------------
ns = np.load("ns_tgv_spectra.npz")
ns_steps = sorted(int(re.search(r"E_(\d+)", k).group(1))
                  for k in ns.files if re.search(r"E_\d+", k))
ns_tt = ns["t_vL"]
def ns_at(tstar):
    i = int(np.argmin(np.abs(ns_tt - tstar)))
    return ns["E_%d" % ns_steps[i]] / K0, ns["eps_%d" % ns_steps[i]], ns_tt[i]

# --- Eq.(1) thermal spectrum, continuous per-unit-k form -----------------
kk_phys = shells * K0              # rad/m
E_th = FSIM * (1.5*KB*T0/RHO0) * 4*np.pi*kk_phys**2 / (2*np.pi)**3

fig, ax = plt.subplots(figsize=(7.2, 5.2))
colors = {4.6: "C0", 8.9: "C1", 16.4: "C2"}
eta_of = {}
for tt, tstar in zip(pick, targets):
    s, fn = frames[tt]
    with h5py.File(fn) as f:
        E_mgd = spectrum(f["velocity"][:].astype(np.float64))
    E_ns, eps_ns, tns = ns_at(tstar)
    eta = (ns["nu"].item()**3/eps_ns)**0.25
    eta_of[tstar] = eta
    c = colors[tstar]
    ax.loglog(kk_phys*eta, E_mgd[shells], color=c, lw=1.4,
              label="MGD t*=%.1f" % tt)
    ax.loglog(kk_phys[:len(E_ns)]*eta, E_ns, "--", color=c, lw=1.2,
              alpha=0.85, label="NS  t*=%.1f" % tns)

eta_ref = eta_of[8.9]
ax.loglog(kk_phys*eta_ref, E_th, "k:", lw=1.6,
          label="Eq.(1), F=%.1e" % FSIM)
ax.loglog(kk_phys*eta_ref, E_th/FSIM, "k-.", lw=1.2, alpha=0.6,
          label="Eq.(1), F=1 (physical gas)")

ax.set_xlabel(r"$k\eta$"); ax.set_ylabel(r"$E(k)$  [m$^3$/s$^2$/rad]")
ax.set_title("TG vortex Re=500, Ma=0.3, Kn=9.7e-4: MGD (DSMC) vs NS")
ax.legend(fontsize=8, ncol=2); ax.grid(which="both", alpha=0.3)
fig.tight_layout(); fig.savefig("fig1a_spectrum.png", dpi=170)
print("saved fig1a_spectrum.png")

# crossover at max-dissipation time: last intersection of NS and Eq.(1)
E_ns, eps_ns, tns = ns_at(8.9)
kx_ = kk_phys[:len(E_ns)]*eta_ref
for Ftag, Eth in (("F=%.1e (ours)" % FSIM, E_th), ("F=1 (physical)", E_th/FSIM)):
    d = np.log10(E_ns / Eth[:len(E_ns)])
    i = np.where(np.diff(np.sign(d)))[0]
    if len(i):
        i0 = i[-1]
        kc = kx_[i0] - d[i0]*(kx_[i0+1]-kx_[i0])/(d[i0+1]-d[i0])
        print("crossover kc*eta ~ %.2f   %s  (paper: 3.1)" % (kc, Ftag))
for tt in pick:
    print("MGD frame step %d -> t*=%.2f" % (frames[tt][0], tt))
