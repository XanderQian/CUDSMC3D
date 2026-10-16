#!/usr/bin/env python3
"""500k shock-dust run summary (killed at step ~283k):
  (a) grain population N(t)            — evacuation curve
  (b) mean grain speed |v|(t)         — acceleration curve
  (c) gas particle count + momentum   — inflow/outflow drift
  (d) gas total energy                — energy drift
"""
import re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG  = "analysis/dust10k_xl.log"
TRAJ = "output/dust10k_xl_traj.csv"
DT   = 1.0e-8                       # s/step

# ---------- solver log -------------------------------------------------------
step_gas, N_gas, momx, E_gas = [], [], [], []
step_pp, N_pp, KE_pp, imp    = [], [], [], []
cur = 0
for line in open(LOG, 'rb').read().decode('utf-8', 'ignore').split('\n'):
    m = re.search(r'step\s+(\d+) \| N=([\d.e+-]+)\s+mom=\(([\d.e+-]+) ', line)
    if m:
        cur = int(m.group(1))
        step_gas.append(cur); N_gas.append(float(m.group(2)))
        momx.append(float(m.group(3)))
        E_gas.append(float(re.search(r'E=([\d.e+-]+) J', line).group(1)))
        continue
    m = re.search(r'pp \| N=(\d+)\s+\|p\|=([\d.e+-]+).*KE=([\d.e+-]+).*cum\|imp\|=([\d.e+-]+)', line)
    if m:
        step_pp.append(cur); N_pp.append(int(m.group(1)))
        KE_pp.append(float(m.group(3))); imp.append(float(m.group(4)))

t_gas  = np.array(step_gas) * DT * 1e3          # ms
N_gas  = np.array(N_gas)
momx   = np.array(momx)
E_gas  = np.array(E_gas)
t_pp   = np.array(step_pp) * DT * 1e3
N_pp   = np.array(N_pp)

# ---------- trajectory csv: exact mean |v| per snapshot ----------------------
rows = []
with open(TRAJ, 'rb') as fh:
    next(fh)
    for line in fh:
        f = line.split(b',')
        if len(f) >= 10 and f[0].strip().isdigit():
            rows.append((int(f[0]), float(f[6]), float(f[7]), float(f[8])))
raw = np.array(rows)
steps_u = np.unique(raw[:, 0])
vmean = np.array([np.linalg.norm(raw[raw[:, 0] == s, 1:], axis=1).mean()
                  for s in steps_u])
tv = steps_u * DT * 1e3

# ---------- figure -----------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharex=True,
                         constrained_layout=True)

axes[0].plot(t_pp, N_pp, 'k-', lw=1.4)
axes[0].set_ylabel('grains in domain')
axes[0].set_title('(a) grain evacuation $N_{pp}(t)$ — all out by t ≈ 1.0 ms')

axes[1].plot(tv, vmean, 'C1-', lw=1.6)
axes[1].set_ylabel('mean |v| [m/s]')
axes[1].set_title('(b) grain acceleration — reaches ≈ 260 m/s ≈ 25% gas speed')

ax = axes[2]
ax.plot(t_gas, momx * 1e7, 'C0-', lw=1.2, label='$p_x$ [$10^{-7}$ kg m/s]')
ax.set_ylabel('gas $p_x$  [$10^{-7}$ kg m/s]')
ax2 = ax.twinx()
ax2.plot(t_gas, N_gas / 1e16, 'C3--', lw=1.2, label='$N_{gas}$')
ax2.set_ylabel('$N_{gas}$ [$10^{16}$]', color='C3')
ax2.tick_params(axis='y', colors='C3')
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='lower right', fontsize=9)
ax.set_title('(c) gas momentum + inventory drift '
             f'(N: {N_gas[0]/1e16:.3f}→{N_gas[-1]/1e16:.3f}e16, '
             f'$p_x$: {momx[0]*1e7:.2f}→{momx[-1]*1e7:.2f}e-7)')

ax = axes[3]
ax.plot(t_gas, E_gas * 1e4, 'C2-', lw=1.2)
ax.set_ylabel('gas E [$10^{-4}$ J]')
ax.set_xlabel('t [ms]')
ax.set_title(f'(d) gas total energy drift '
             f'({E_gas[0]*1e4:.4f}→{E_gas[-1]*1e4:.4f}e-4 J, '
             f'{100*(E_gas[-1]/E_gas[0]-1):+.1f}%)')

for a in axes:
    a.axvspan(0.85, 1.0, color='grey', alpha=0.15)
axes[0].text(0.86, 8000, 'cloud\negress', fontsize=9, color='grey')
for a in axes: a.margins(x=0.01)

fig.savefig('analysis/dust10k_xl_summary.png', dpi=150)
print('N_pp final nonzero step:', step_pp[np.nonzero(N_pp)[0][-1]])
print('gas: N %+.1f%%, px %+.1f%%, E %+.1f%% over %.2f ms' % (
    100*(N_gas[-1]/N_gas[0]-1), 100*(momx[-1]/momx[0]-1),
    100*(E_gas[-1]/E_gas[0]-1), t_gas[-1]))
print('mean|v| reached %.0f m/s' % vmean.max())
