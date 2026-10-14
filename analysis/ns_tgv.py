"""Pseudo-spectral incompressible Navier-Stokes solver for the Taylor-Green
vortex — Navier-Stokes reference curves for the McMullen et al. (PRL 128,
114501) Fig.1-style comparison.

Domain period 2 pi L, fundamental wavenumber k0 = 1/L.
Re = V L/nu = 500, V = 92.35 m/s, L = 1e-4 m -> nu = 1.847e-8 m^2/s.
Grid 128^3 (kmax = 128 k0 -> kmax*eta ~ 3.7 > paper crossover kc eta ~ 3.1).
RK4, vorticity form: dw/dt = curl(u x w) - nu k^2 w,  u = curl^{-1}(-w).
Saves spectra + epsilon(t) at each snapshot step to ns_tgv_spectra.npz.
"""
import numpy as np, time, sys

L   = 1e-4
V   = 92.35
NU  = V * L / 500.0
N   = 128
K0  = 1.0 / L
DT  = 2e-8                                # RK4 stable: U*kmax*dt ~ 2.4
STEPS = int(16.8 * (L / V) / DT)          # ~910 steps -> tV/L ~ 16.8
SNAP  = 100                               # tV/L per step = 0.0185 -> snap every ~1.85

kx = np.fft.fftfreq(N) * N * K0
KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
K2  = KX**2 + KY**2 + KZ**2
invK2 = np.zeros_like(K2); invK2[1:] = 1.0 / K2[1:]
kb  = np.round(np.sqrt(K2) / K0).astype(int)
KMAX_BIN = kb.max()

def curl_inv(w_hat):
    ux = 1j * (KY * w_hat[2] - KZ * w_hat[1]) * invK2
    uy = 1j * (KZ * w_hat[0] - KX * w_hat[2]) * invK2
    uz = 1j * (KX * w_hat[1] - KY * w_hat[0]) * invK2
    return np.stack([ux, uy, uz])

def rhs(w_hat):
    u = np.stack([np.fft.ifftn(c).real for c in curl_inv(w_hat)])
    w = np.stack([np.fft.ifftn(c).real for c in w_hat])
    a = np.stack([u[1]*w[2] - u[2]*w[1],
                  u[2]*w[0] - u[0]*w[2],
                  u[0]*w[1] - u[1]*w[0]])
    a_hat = np.stack([np.fft.fftn(c) for c in a])
    dw = np.stack([1j * (KY * a_hat[2] - KZ * a_hat[1]),
                   1j * (KZ * a_hat[0] - KX * a_hat[2]),
                   1j * (KX * a_hat[1] - KY * a_hat[0])])
    return dw - NU * K2 * w_hat

# TG initial field -> vorticity (spectral)
x  = (np.arange(N) / N) * 2*np.pi*L - np.pi*L
X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
u0 = np.stack([
     V * np.sin(K0*X) * np.cos(K0*Y) * np.cos(K0*Z),
    -V * np.cos(K0*X) * np.sin(K0*Y) * np.cos(K0*Z),
     np.zeros_like(X)])
uk = np.stack([np.fft.fftn(c) for c in u0])
w_hat = np.stack([np.fft.fftn(c) for c in (
    np.fft.ifftn(1j*(KY*uk[2]-KZ*uk[1])).real,
    np.fft.ifftn(1j*(KZ*uk[0]-KX*uk[2])).real,
    np.fft.ifftn(1j*(KX*uk[1]-KY*uk[0])).real)])

def spectrum(w_hat):
    E = np.zeros(KMAX_BIN + 1)
    for c in curl_inv(w_hat):
        np.add.at(E, kb.ravel(), (0.5*np.abs(c)**2 / N**6).ravel())
    return E

def epsilon(w_hat):
    # eps = nu * mean(omega^2);  <w^2> = sum_k |w_hat|^2 / N^6 (Parseval)
    w2 = np.sum(np.abs(w_hat)**2)
    return NU * w2 / N**6

def ke_total(w_hat):
    uh = curl_inv(w_hat)
    return 0.5 * np.sum(np.abs(uh)**2) / N**6

# ---------------------------------------------------------------- main ----
snaps = {}
tt = []
t0 = time.time()
for step in range(1, STEPS + 1):
    k1 = rhs(w_hat)
    k2 = rhs(w_hat + 0.5*DT*k1)
    k3 = rhs(w_hat + 0.5*DT*k2)
    k4 = rhs(w_hat + DT*k3)
    w_hat += DT*(k1 + 2*k2 + 2*k3 + k4)/6.0
    if step % SNAP == 0 or step == STEPS:
        tvL = step * DT / (L / V)
        snaps[step] = (spectrum(w_hat), epsilon(w_hat), ke_total(w_hat))
        tt.append(tvL)
        print("step %6d  tV/L=%6.2f  KE=%.4e  eps=%.4e  (%.0fs elapsed)"
              % (step, tvL, ke_total(w_hat), epsilon(w_hat), time.time()-t0),
              flush=True)

kk = np.arange(1, KMAX_BIN + 1) * K0
out = {"k": kk, "t_vL": np.array(tt), "nu": NU, "L": L, "V": V}
for st, (E, eps, ke) in snaps.items():
    out["E_%d" % st] = E[1:]
    out["eps_%d" % st] = eps
    out["ke_%d" % st] = ke
np.savez("ns_tgv_spectra.npz", **out)
print("saved ns_tgv_spectra.npz")
