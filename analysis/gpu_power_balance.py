#!/usr/bin/env python3
"""GPU power / utilisation timeline (nvidia-smi dmon) vs solver balance log.

Fig (analysis/gpu_power_balance.png):
  (a) per-GPU power draw [W]
  (b) per-GPU SM utilisation [%]
  (c) per-GPU memory-controller utilisation [%]
  (d) solver imbalance factor I + AMR leaf count (rank 0) vs step
"""
import re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DMON = "analysis/gpudmon.log"
BAL  = "analysis/bal_xl.log"

# ---------- parse nvidia-smi dmon ------------------------------------------
# cols: Time gpu pwr gtemp mtemp sm mem enc dec jpg ofa fb bar1 ccpm
t_all, gpu, pwr, sm, mem = [], [], [], [], []
for line in open(DMON):
    f = line.split()
    if len(f) < 7 or not f[0][0].isdigit():
        continue
    h, m, s = map(int, f[0].split(':'))
    t_all.append(h*3600 + m*60 + s)
    gpu.append(int(f[1])); pwr.append(float(f[2]))
    sm.append(float(f[5]));  mem.append(float(f[6]))
t = np.array(t_all); t -= t[0]
gpu = np.array(gpu); pwr = np.array(pwr)
sm  = np.array(sm);  mem = np.array(mem)

# ---------- parse solver log -------------------------------------------------
steps, I, leaves = [], [], []
for line in open(BAL):
    m = re.search(r'step\s+(\d+) \|', line)
    if m: cur = int(m.group(1))
    m = re.search(r'load: I=([\d.]+)', line)
    if m and 'cur' in dir(): steps.append(cur); I.append(float(m.group(1)))
    m = re.search(r'amr: leaves=(\d+)', line)
    if m: leaves.append((cur, int(m.group(1))))
leaves = np.array(leaves)

# ---------- figure -----------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharex=False,
                         gridspec_kw={'height_ratios':[1,1,1,1.2]},
                         constrained_layout=True)
cols = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']
for g in range(4):
    sel = gpu == g
    axes[0].plot(t[sel], pwr[sel], color=cols[g], lw=1.2, label=f'GPU{g}')
    axes[1].plot(t[sel], sm[sel],  color=cols[g], lw=1.2)
    axes[2].plot(t[sel], mem[sel], color=cols[g], lw=1.2)

axes[0].axhline(250, color='k', ls=':', lw=1, label='250 W cap')
axes[0].set_ylabel('power [W]'); axes[0].set_ylim(0, 100)
axes[0].legend(ncol=5, fontsize=9, loc='lower right')
axes[0].set_title('4× Tesla V100 — Ma5 ellipse quadtree-AMR + Phase-A balance, 200k steps')

axes[1].set_ylabel('SM util [%]'); axes[1].set_ylim(0, 100)
axes[2].set_ylabel('mem ctrl util [%]'); axes[2].set_ylim(0, 60)
axes[2].set_xlabel('wall time [s]  (dmon -d 5)')
t0, t1 = t[pwr > 50].min(), t[pwr > 50].max()
for a in axes[:3]: a.set_xlim(t0 - 40, t1 + 40)

ax = axes[3]
ax.plot(steps, I, 'k-', lw=1.2, label='imbalance $I=w_{max}/w_{mean}$')
ax.axhline(1.05, color='r', ls='--', lw=1, label='thresh 1.05')
ax.set_ylabel('I'); ax.set_ylim(0.98, 1.12)
ax.set_xlabel('step')
ax2 = ax.twinx()
ax2.plot(leaves[:,0], leaves[:,1], color='purple', lw=1, alpha=0.6,
         label='AMR leaves (rank 0)')
ax2.set_ylabel('leaves', color='purple')
ax2.tick_params(axis='y', colors='purple')
h1,l1 = ax.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, loc='upper right', fontsize=9)
ax.set_title('solver-side imbalance factor + AMR leaf evolution '
             '(steady state: I ≈ 1.00, no repartition needed)')

fig.savefig('analysis/gpu_power_balance.png', dpi=150)

# ---------- summary stats ----------------------------------------------------
busy = pwr > 50
print(f'busy window: {t[busy].min():.0f} - {t[busy].max():.0f} s')
for g in range(4):
    sel = (gpu == g) & busy
    print(f'GPU{g}: pwr {pwr[sel].mean():.1f}±{pwr[sel].std():.1f} W  '
          f'sm {sm[sel].mean():.1f}±{sm[sel].std():.1f} %  '
          f'mem {mem[sel].mean():.1f} %')
print('I: mean %.3f  max %.3f  (n=%d)' % (np.mean(I), np.max(I), len(I)))
