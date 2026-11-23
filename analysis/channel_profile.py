#!/usr/bin/env python3
"""Turbulent channel diagnostics: u(y) profile vs laminar parabola,
Mach slices, wall-density/temperature, measured Re_tau."""
import sys, numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

F   = sys.argv[1] if len(sys.argv) > 1 else "output/channel_turb_010000.h5"
G   = float(sys.argv[2]) if len(sys.argv) > 2 else 3.4e7   # body force
LYM = float(sys.argv[3]) if len(sys.argv) > 3 else 3.3125e-4
M   = 6.633e-26          # Ar mass
KB  = 1.381e-23
MU0 = 2.11e-5            # VSS mu_ref at 273 K
OM  = 0.81

with h5py.File(F) as f:
    vel = f["velocity"][:]          # (nz,ny,nx,3)
    nd  = f["number_density"][:]    # (nz,ny,nx)
    tt  = f["temperature_tr"][:]

nz, ny, nx, _ = vel.shape
Ly = LYM                              # m
dlt = Ly / 2
y = (np.arange(ny) + 0.5) / ny * Ly

u  = vel[..., 0].mean(axis=(0, 2))            # <u>(y)
Ub = u.mean()
rho  = nd * M
rho_w = rho[:, [0, -1], :].mean()
Tw  = tt[:, [0, -1], :].mean()
mu_w  = MU0 * (Tw / 273.0) ** OM
nu_w  = mu_w / rho_w
tau_w = rho.mean() * dlt * G                  # force balance
u_tau = np.sqrt(tau_w / rho_w)
Re_tau = u_tau * dlt / nu_w
T_c   = tt[:, ny//2, :].mean()

# y+ and u+ (wall units, both walls folded)
dw = y.copy(); dw[ny//2:] = Ly - y[ny//2:]
yplus = dw * u_tau / nu_w
uplus = u / u_tau
uplus = np.where(np.arange(ny) < ny//2, uplus, uplus[::-1])
yp_h  = np.where(np.arange(ny) < ny//2, yplus, yplus[::-1])

# laminar parabola with same Ub
upar = 1.5 * Ub * (1 - ((y - dlt) / dlt) ** 2)

fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

mach = np.linalg.norm(vel, axis=3) / np.sqrt(np.maximum(1.667*KB*tt/M, 1.0))
im = ax[0,0].imshow(mach[nz//2].T, origin='lower', cmap='turbo',
                    extent=[0, Ly*2e6, 0, Ly*1e6], aspect='auto', vmin=0, vmax=3.5)
ax[0,0].set_title('Mach — xy mid-z slice'); ax[0,0].set_xlabel('x [um]'); ax[0,0].set_ylabel('y [um]')
fig.colorbar(im, ax=ax[0,0], shrink=0.85)

im = ax[0,1].imshow(mach[:, ny//8, :].T, origin='lower', cmap='turbo',
                    extent=[0, Ly*2e6, 0, Ly*1e6], aspect='auto', vmin=0, vmax=3.5)
ax[0,1].set_title(f'Mach — xz slice at y={y[ny//8]*1e6:.0f} um (near wall)')
ax[0,1].set_xlabel('x [um]'); ax[0,1].set_ylabel('z [um]')
fig.colorbar(im, ax=ax[0,1], shrink=0.85)

ax[1,0].plot(y*1e6, u, 'k-', lw=1.8, label='DSMC <u>(y)')
ax[1,0].plot(y*1e6, upar, 'r--', lw=1.4, label='laminar parabola (same $U_b$)')
ax[1,0].set_xlabel('y [um]'); ax[1,0].set_ylabel('<u> [m/s]')
ax[1,0].set_title(f'mean profile — Ub={Ub:.0f} m/s, '
                  f'$u_\\tau$={u_tau:.0f}, $Re_\\tau$={Re_tau:.0f}')
ax[1,0].legend(fontsize=9)

a = ax[1,1]
a.plot(y*1e6, rho.mean(axis=(0,2))/rho.mean(), 'C0-', label='n/<n>')
a.set_ylabel('density ratio', color='C0')
a2 = a.twinx()
a2.plot(y*1e6, tt.mean(axis=(0,2)), 'C3-', label='T')
a2.set_ylabel('T [K]', color='C3'); a2.tick_params(axis='y', colors='C3')
a.set_xlabel('y [um]'); a.set_title('density & temperature profiles')
fig.savefig('analysis/channel_turb.png', dpi=160)

print(f'Ub={Ub:.1f} m/s  Ma_b={Ub/322.5:.2f}  u_tau={u_tau:.1f} m/s')
print(f'rho_w/rho_mean={rho_w/rho.mean():.2f}  Tw={Tw:.0f}K  T_c={T_c:.0f}K')
print(f'nu_w={nu_w:.2e} m2/s  Re_tau={Re_tau:.0f}')
