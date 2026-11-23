#!/usr/bin/env python3
"""Fig.3 validation: DSMC cylinder drag vs exact free-molecular cylinder drag.

Reference theory (derived, not looked up):
  Gas: Maxwellian bulk velocity u_p*xhat, T, sigma^2=kT/m=c0^2/2.
  For a surface patch with outward normal n=(cos th, sin th):
    w = v.n ~ N(mu, sigma^2),  mu = u_p*cos th
    A(mu) = E[(-w)_+]      = sigma*phi(mu/sigma) - mu*Phi(-mu/sigma)
    B(mu) = E[w*(-w)_+]    = -[(mu^2+sigma^2)*Phi(-mu/sigma) - mu*sigma*phi(mu/sigma)]
  Incident momentum flux:
    Ndot  = n * A                      (number flux / m^2 s)
    Px    = n*m*[ cos th*B + u_p*sin^2 th*A ]   (x-momentum flux into surface)
  Outgoing diffuse-isothermal at T_p=T: rate Ndot(th), mean vel = c0*sqrt(pi)/2 * n
    -> outgoing x-momentum = Ndot * m * c0*sqrt(pi)/2 * cos th
  Force per unit length (cylinder):  F/L = R * int_0^2pi (Px - Pout_x) dth
  Force (sphere):                    F   = int_0^pi  (Px - Pout_x) 2 pi R^2 sin th dth

Cross-check: the sphere branch reproduces Epstein Eq.9 of Gallis et al. 2001
at s->0 (verified to 0.1%), validating the machinery; the cylinder branch is
then the correct reference for our z-extruded circle.

The periodic-box run is a FREE-DECAY experiment: gas drift momentum decays
exponentially (tau ~ 5000 steps) as the circle absorbs it, sweeping the whole
speed-ratio range in one run.  Per diag print we get
    s_inst = mom_x / (M_gas * c0(T(t))),   T(t) = (2/(3 k N))(E - 1/2 M u^2)
    Cf_inst = F_tally / (rho * c0^2 * 2RL)
giving a continuous Cf(s) curve (binned).  DSMC logs: output/drag_fig3_s*.log.
"""
import re, glob
import numpy as np
from math import pi, sqrt, erf as _erf

# ---- physics constants (Gallis Table I conditions) ----
M_AR   = 66.3e-27        # kg
T0     = 273.0
KB     = 1.380649e-23
P      = 13.33           # Pa
N_G    = P/(KB*T0)       # number density
C0     = sqrt(2*KB*T0/M_AR)
SIG    = C0/sqrt(2.0)    # per-component gaussian sigma at T0
R_CYL  = 2.5e-4
LZ     = 7.8125e-6
LX, LY = 4.0e-3, 4.0e-3
VOL    = LX*LY*LZ
M_GAS  = N_G*M_AR*VOL    # total real gas mass
RHO    = N_G*M_AR
AREA   = 2*R_CYL*LZ      # projected area 2RL
DT     = 1.0e-8
N_REAL = N_G*VOL         # real molecule count (for T from E)

_erf = np.vectorize(_erf)
def Phi(x): return 0.5*(1.0+_erf(x/sqrt(2.0)))
def phi(x): return np.exp(-0.5*x*x)/sqrt(2*pi)

def fm_drag(up, kind="cyl", T=T0, nth=4000):
    """Exact free-molecular drag on diffuse body, gas drifting +x at temp T."""
    sig = sqrt(KB*T/M_AR); c0 = sig*sqrt(2.0)
    def A(mu): return sig*phi(mu/sig) - mu*Phi(-mu/sig)
    def B(mu): return -((mu*mu+sig*sig)*Phi(-mu/sig) - mu*sig*phi(mu/sig))
    if kind == "cyl":
        th = np.linspace(0, 2*pi, nth, endpoint=False)
        mu = up*np.cos(th)
        Av, Bv = A(mu), B(mu)
        inc  = np.cos(th)*Bv + up*np.sin(th)**2*Av
        outx = Av*(c0*sqrt(pi)/2.0)*np.cos(th)
        return R_CYL*N_G*M_AR*np.trapezoid(inc - outx, th)*LZ
    else:
        th = np.linspace(0, pi, nth)
        mu = up*np.cos(th)
        Av, Bv = A(mu), B(mu)
        inc  = np.cos(th)*Bv + up*np.sin(th)**2*Av
        outx = Av*(c0*sqrt(pi)/2.0)*np.cos(th)
        return np.trapezoid(N_G*M_AR*(inc-outx)*2*pi*R_CYL**2*np.sin(th), th)

def epstein_sphere(up):
    s = up/C0
    return N_G*M_AR*C0**2*pi*R_CYL**2*s*(8.0/(3*sqrt(pi)) + sqrt(pi)/3.0)

# ---------- parse logs ----------
pat_step = re.compile(r"step (\d+) \| N=(\S+)  mom=\((\S+) (\S+) (\S+)\)  E=(\S+) J")
pat_body = re.compile(r"body0  F=\((\S+) (\S+) (\S+)\) N")

def parse_log(path):
    st, mx, E = [], [], []
    fx = []
    for line in open(path):
        m = pat_step.search(line)
        if m:
            st.append(int(m.group(1))); mx.append(float(m.group(3)))
            E.append(float(m.group(6))); continue
        b = pat_body.search(line)
        if b and st:
            fx.append(float(b.group(1)))
    n = min(len(fx), len(st))
    return np.array(st[:n]), np.array(mx[:n]), np.array(E[:n]), np.array(fx[:n])

def extract_curve(path):
    """Return per-print (s, Cf, F) along the free-decay trajectory."""
    st, mx, E, fx = parse_log(path)
    u   = mx/M_GAS                                  # instantaneous drift speed
    Eth = E - 0.5*M_GAS*u**2                        # subtract drift KE
    Tt  = np.clip(Eth*(2.0/3.0)/(N_REAL*KB), 50, 2000)
    c0t = np.sqrt(2*KB*Tt/M_AR)
    s   = u/c0t
    Cf  = fx/(RHO*c0t**2*AREA)
    ok  = (st > 2000) & (s > 1e-3)                  # skip startup transient
    return s[ok], Cf[ok], fx[ok], Tt[ok]

if __name__ == "__main__":
    up = 0.05*C0
    print(f"[check] sphere FM s=0.05: quad={fm_drag(up,'sphere'):.4e} "
          f"Epstein={epstein_sphere(up):.4e} ratio={fm_drag(up,'sphere')/epstein_sphere(up):.4f}")

    ss = np.logspace(-2, np.log10(3), 200)
    Fc = np.array([fm_drag(s*C0, "cyl") for s in ss])
    Cfc = Fc/(RHO*C0**2*AREA)

    logs = sorted(glob.glob("output/drag_fig3_s*.log"))
    curves = []
    for f in logs:
        s, cf, fx, Tt = extract_curve(f)
        tag = f.split("_s")[-1].split(".")[0]
        if len(s) == 0:
            print(f"{tag}: no data yet"); continue
        print(f"{tag}: {len(s)} samples, s range {s.min():.3f}-{s.max():.2f}, "
              f"T range {Tt.min():.0f}-{Tt.max():.0f} K")
        curves.append((tag, s, cf))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"1p0":"tab:red","0p3":"tab:orange","0p1":"tab:green",
              "0p03":"tab:blue","2p0":"tab:purple"}
    ax[0].plot(ss, Cfc, 'k-', lw=2, label="FM cylinder theory (exact)")
    for tag, s, cf in curves:
        # bin in s for readability
        bins = np.logspace(np.log10(max(s.min(),1e-3)), np.log10(s.max()), 40)
        idx = np.digitize(s, bins)
        bs, bm, be = [], [], []
        for i in range(1, len(bins)):
            m = idx == i
            if m.sum() >= 2:
                bs.append(np.sqrt(bins[i-1]*bins[i]))
                bm.append(cf[m].mean()); be.append(cf[m].std()/sqrt(m.sum()))
        if bs:
            ax[0].errorbar(bs, bm, yerr=be, fmt='o', ms=4, capsize=2,
                           color=colors.get(tag), alpha=0.8,
                           label=f"DSMC run s0={tag.replace('p','.')}")
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel("speed ratio  $s = u_p/c_0$")
    ax[0].set_ylabel("$C_f = F/(\\rho c_0^2\\, 2RL)$")
    ax[0].set_title("Cylinder drag vs speed ratio — Gallis Fig.3 analog\n"
                    "Ar 13.33 Pa, Kn$_r$=1.5, resolved body, 512$^2$x500")
    ax[0].grid(alpha=0.3, which='both'); ax[0].legend(fontsize=8)

    # drag ratio panel
    for tag, s, cf in curves:
        bins = np.logspace(np.log10(max(s.min(),1e-3)), np.log10(s.max()), 30)
        idx = np.digitize(s, bins)
        bs, bm, be = [], [], []
        for i in range(1, len(bins)):
            m = idx == i
            if m.sum() >= 3:
                smid = np.sqrt(bins[i-1]*bins[i])
                th = fm_drag(smid*C0, "cyl")/(RHO*C0**2*AREA)
                bs.append(smid); bm.append(cf[m].mean()/th)
                be.append(cf[m].std()/sqrt(m.sum())/th)
        if bs:
            ax[1].errorbar(bs, bm, yerr=be, fmt='o', ms=4, capsize=2,
                           color=colors.get(tag), alpha=0.8, label=f"s0={tag.replace('p','.')}")
    ax[1].axhline(1.0, color='k', ls='--', lw=1)
    ax[1].set_ylim(0, 2)
    ax[1].set_xscale('log')
    ax[1].set_xlabel("speed ratio  $s = u_p/c_0$")
    ax[1].set_ylabel("$C_f^{DSMC}/C_f^{FM}$")
    ax[1].set_title("finite-Kn departure (resolved body vs test-particle)")
    ax[1].grid(alpha=0.3, which='both'); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("output/fig3_drag_compare.png", dpi=150)
    print("wrote output/fig3_drag_compare.png")
