#!/usr/bin/env python3
"""Generate grain_cloud_2048x512.yaml: 64 finite-size grains in a 2-D channel."""
import random, math, sys

# ---- design parameters ----
nx, ny, nz = 2048, 512, 1
Lx, Ly = 0.2048, 0.0512            # m
Lz = Lx / nx                        # one cell thick -> 2.048e-4? no, set equal to dx
domain_hi = [Lx, Ly, Lx / nx]

r = 0.001                           # grain radius, m (D = 2 mm)
ncloud = 64
cx, cy = 0.080, Ly / 2.0            # cloud center
Rcloud = 0.015                      # cloud radius
min_sep = 2.2 * r                   # center-to-center minimum

random.seed(20261014)
positions = []
max_attempts = 100000
for i in range(ncloud):
    for _ in range(max_attempts):
        theta = random.uniform(0, 2 * math.pi)
        rad = Rcloud * math.sqrt(random.uniform(0, 1))
        x = cx + rad * math.cos(theta)
        y = cy + rad * math.sin(theta)
        # keep whole grain inside y-walls with a 1-dx margin
        if y - r < 2 * domain_hi[2] or y + r > Ly - 2 * domain_hi[2]:
            continue
        if x - r < 2 * domain_hi[2]:
            continue
        ok = True
        for (xp, yp) in positions:
            if (x - xp) ** 2 + (y - yp) ** 2 < min_sep ** 2:
                ok = False
                break
        if ok:
            positions.append((x, y))
            break
    else:
        raise RuntimeError(f"Could not place grain {i+1}/{ncloud} without overlap")

# ---- Kn=0.05 on D=2mm -> n0=1.294e22 (same as cyl_kn001 on 1cm cylinder) ----
# lambda = 1/(sqrt(2)*pi*d_ref^2*n) = 1e-4 m for n=1.294e22 (N2 d_ref=4.17e-10)
# Kn_D = lambda/(2r) = 1e-4/2e-3 = 0.05
n0 = 1.294e22
T0 = 300.0
gamma = 1.4
Rspecific = 296.8                   # J/kg/K for N2
a = math.sqrt(gamma * Rspecific * T0)
Ma = 3.0
u = Ma * a                          # m/s

# mass chosen so response time tau_p ~ 0.5 * flow-through time / (u/a)?
# Approx target St = O(1) based on Lx convective time: tau_f = Lx/u = 1.9e-4 s
# Continuum drag at n0: F' ~ 0.5*rho*u^2*Cd*A, with Cd~1.5, A=pi*r^2
rho = n0 * 4.65e-26                 # kg/m3
A = math.pi * r * r
tau_f = Lx / u
# linearised drag dF/dv ~ rho*u*Cd*A (for Stokes-like perturbation at v~u)
tau_p_target = 0.5 * tau_f          # moderate St ~ 0.5
mass = tau_p_target * rho * u * 1.5 * A
inertia = 0.5 * mass * r * r        # disk about z, also used for x/y by code default

print(f"# Generated grain cloud: {ncloud} grains r={r}, mass={mass:.3e} kg, I={inertia:.3e}", file=sys.stderr)
print(f"# Inflow Ma={Ma}, u={u:.1f} m/s, a={a:.1f} m/s, n0={n0:.3e}, Kn_D={1e-4/(2*r):.3f}", file=sys.stderr)
print(f"# St_target = {tau_p_target/tau_f:.2f}", file=sys.stderr)

# ---- emit YAML ----
out_path = "examples/grain_cloud_2048x512.yaml"
with open(out_path, "w") as f:
    f.write(f"# 64 finite-size grains in a 2-D channel, Ma={Ma}, Kn_D=0.05, ppc={100}\n")
    f.write(f"# Target St ~ 0.5 (mass = {mass:.3e} kg, r = {r} m)\n")
    f.write("domain:\n")
    f.write(f"  lo:   [0.0, 0.0, 0.0]\n")
    f.write(f"  hi:   [{Lx}, {Ly}, {domain_hi[2]}]\n")
    f.write(f"  cells: [{nx}, {ny}, {nz}]\n\n")
    f.write("gas:\n")
    f.write("  species: {name: N2}\n")
    f.write("  fn: 0.0\n")
    f.write(f"  t0: {T0}\n")
    f.write(f"  n0: {n0:.4e}\n")
    f.write(f"  v0: [{u:.1f}, 0.0, 0.0]\n\n")
    f.write("boundaries:\n")
    f.write(f"  x-: {{type: inlet, T: {T0}, vel: [{u:.1f}, 0.0, 0.0], n_in: {n0:.4e}}}\n")
    f.write("  x+: {type: outlet}\n")
    f.write(f"  y-: {{type: wall_diffuse, T: {T0}, alpha: 1.0}}\n")
    f.write(f"  y+: {{type: wall_diffuse, T: {T0}, alpha: 1.0}}\n")
    f.write("  z-: {type: periodic}\n")
    f.write("  z+: {type: periodic}\n\n")
    f.write("surfaces:\n")
    for i, (x, y) in enumerate(positions):
        zc = domain_hi[2] / 2.0
        f.write(f"  - type: circle\n")
        f.write(f"    center: [{x:.6f}, {y:.6f}, {zc:.6f}]\n")
        f.write(f"    radius: {r}\n")
        f.write(f"    T: {T0}\n")
        f.write(f"    alpha: 1.0\n")
        f.write(f"    mass: {mass:.6e}\n")
        f.write(f"    inertia: [{inertia:.6e}, {inertia:.6e}, {inertia:.6e}]\n")
        f.write("    free_trans: [1, 1, 0]\n")
        f.write("    free_rot:   [0, 0, 1]\n")
        f.write("    restitution: 0.8\n")
        f.write("    friction: 0.3\n")
    f.write("\nrun:\n")
    f.write("  dt: 1.0e-8\n")
    f.write("  steps: 50000\n")
    f.write("  ppc: 100\n")
    f.write("  sample_every: 10\n")
    f.write("  diag_every: 500\n")
    f.write("  output_every: 2500\n")
    f.write("  seed: 20261014\n")
    f.write("  collision_model: vss\n")
    f.write("  exchange: nccl\n")
    f.write("  output_prefix: output/grain_cloud_2048x512\n")

print(f"wrote {out_path}")
