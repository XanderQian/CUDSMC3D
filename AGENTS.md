# AGENTS.md — CUDSMC3D

Modernized 3-D DSMC solver (formerly MordenCPPNS3D).  C++23 host / CUDA C++20
device, single GPU per rank, sorted-particle (SPARTA-style) organization,
VSS + Larsen-Borgnakke internal energy, multi-species, NCCL intra-node +
CUDA-aware MPI inter-node migration, analytic level-set immersed bodies.

Everything lives under `src/` (flat layout, namespace `dsmc`).

## Environment

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate hpc
```

CUDA 12.8 | GCC 14.4 | CMake 4.x | Ninja | OpenMPI 5.0.10 | NCCL 2.32 |
parallel HDF5 1.14 | yaml-cpp | Catch2 v3.  GPUs: RTX 2060 SUPER (sm_75) +
Tesla V100 (sm_70), PCIe only (no NVLink).

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="70;75"
cmake --build build
```

Host `.cpp` = C++23; `.cu` = CUDA C++20 (nvcc 12.8 rejects `-std=c++23`).
Shared headers (`core/`, `gas/`, `surf/`, `particle/`, `mesh/`, `bc/`) must
stay C++20-clean — they are compiled by nvcc.

## Test / verify

```bash
./build/dsmc_tests                       # host + GPU unit tests (no MPI)
cd build && ctest --output-on-failure    # full suite incl. MPI tests
mpirun -n 2 --mca opal_cuda_support 1 ./build/dsmc_mpi_tests
./build/dsmc examples/couette3d.yaml     # single-rank smoke
./build/dsmc examples/sphere3d.yaml      # analytic-geometry smoke
```

`--mca opal_cuda_support 1` is required for CUDA-aware MPI under mpirun.
Catch2 3.16 defaults to `--order rand` with per-process seeds — MPI tests
MUST pin `TestRunOrder::Declared` + a shared seed or ranks exchange
mismatched tags (test_exchange_mpi.cpp already does this).

## Conventions / gotchas

- Indexing: x-fastest `idx = x + nx*y + nx*ny*z`. XDMF dims written z,y,x.
- Negative/out-of-domain coords: `floor` before `Index` cast.
- Migration: sequential per-axis `mark_axis` passes; `k_pack` clears flags;
  never migrate through `phys_face`.
- Specular wall: `x_new = 2*plane - x`. Inlet normal velocity: `-sgn * ...`.
- RNG: PCG32, seeded lazily per use-site (`k_move` only seeds when a wall
  or body interaction actually needs it — curand_init was a bottleneck).
  `Pcg::seed(s, seq, off)` MUST strong-hash all three inputs (splitmix64):
  a plain `(seq ^ off)` increment makes `seq^off`-equal pairs produce the
  IDENTICAL stream — emitted particle i once cloned init particle
  `i^(0x9E37+step)`'s full (y,z,v) every step, a self-reinforcing frozen
  inlet stripe pattern.
- No runtime `cudaMalloc` in the solver hot path: ~80% VRAM arena at
  start-up; cub temp storage queried once via `cub_temp_bytes()`.
- Atomics: shared-memory/block reductions only; never per-particle global
  atomics on a handful of addresses.
- Larsen-Borgnakke exchange: SPARTA/Bird serial form — E_Dispose starts at
  e_tr, then PER-PARTICLE modes are tested at 1/Z; an accepted mode adds its
  old energy to the pool and redraws e' = f*E where
  f = 1 - u^{1/(2.5-omega_pair)} for zeta=2 (general: sample_bl(zeta/2-1,
  1.5-omega)).  The exponent is the PAIR's VSS translational dof, NOT the
  drawn mode's zeta — getting this wrong makes rotation systematically
  steal translational energy (measured T_tr ~ T/2, T_rot ~ 1.7T).  Leftover
  pool -> e_tr, clamped >= 0.
- `config`: `fn: 0` auto-derives weight from `n0*V_cell/ppc`; `gas.n`
  must be reset to 0 before the species sequence parse.  YAML keys are
  silently ignored when misspelt — the gas drift key is `v0`, the inlet
  density key is `n_in` (a `drift:`/`n:` typo once produced a silently
  starving domain: no inflow, exponential N decay).
- MPI collectives are sequence-matched — NEVER call one inside
  `if (is_root)` or behind a rank-dependent branch: a latent
  `allreduce_sum` inside the diagnostics fprintf once collided with the
  next collective (MPI_ERR_TRUNCATE on every multi-rank run).

## Analytic surfaces (surf/)

- One quadric covers all four shapes:
  `phi = sum_i (R^T (x-c))_i^2 * inv_axes2_i - 1`  (<0 inside, 0 surface).
  `circle`/`ellipse` are z-extruded (`inv_axes2[2] = 0`); `sphere`/`ellipsoid`
  finite in all 3.  Orientation: quaternion (w,x,y,z); ellipse accepts a
  planar `angle` (degrees, about z) in YAML.
- `SurfTable` (<= 64 bodies) is staged in `__constant__ g_surf` via
  `upload_surf_table()` before each kernel launch — fixed capacity, POD,
  no dynamic device allocation and well under the 64 KB constant-memory
  budget (~12 KB for 64 bodies).
- `k_move` is a bounded (<=8) segment walk: earliest of {physical face,
  body entry} wins each leg; `exclude` + `root_tol` prevent t=0 re-hits;
  `exclude` must be RESET on face hits; leftover `v*t_rem` flies free
  after the loop (missing this makes particles freeze at contacts).
- `image_shifts` wraps bodies by +/- period on globally periodic axes so
  near-edge particles see the wrapped image.
- Prescribed rigid motion (phase A):
  `center`/`quat` are the step-START anchor; `Solver::surf_` is advanced
  once per step (`advance_bodies`: centre += vel*dt, `surf::advance_quat`,
  wrap on globally periodic axes).  Inside `k_move` a body is evaluated at
  `surf::at(b, tau)` for the step-local time tau; the segment entry solves
  `ray_entry(at(b,tau), x, seg - vel*t_rem)` — the moving-boundary
  quadratic stays exact for translation.  `contact_fixup(tau)` re-runs the
  t=0 contact check each bounce so a moving body that engulfs the particle
  mid-step is corrected (exclude applies only when level >= 0, SPARTA
  semantics); `any_moving` skips this when all bodies are static.  Wall
  model acts in the moving frame: `v_wall = vel + omega x lever` at the
  contact instant tau_c.  Rotation changes the level set only for
  non-axisymmetric bodies — for ellipsoid/ellipse the per-segment
  orientation is frozen (swept-quadric solve deferred); spheres/circles
  are rotation-invariant so omega only enters through v_wall.
- Two-way coupling (phase B — free rigid bodies): `mass > 0` turns a body
  free — `vel`/`omega` become state variables.  Every body contact in
  `k_move` (incl. the contact-fixup bounce) tallies the impulse
  `dp = m*fn*(v_before - v_after)` and `lever x dp` into
  `sc_.body_ft[6b..6b+5]` (N s / N m s, double atomicAdd — <= 8 bodies so
  contention is bounded).  `advance_bodies` copies it down, MPI_Allreduce
  SUMs across ranks (body state is replicated, not partitioned), kicks
  only free bodies (`surf::kick_body`: `v += imp/m`,
  `omega += R diag(1/I) R^T ang`, gated by `free_trans`/`free_rot` masks),
  then advances centre+quat for every moving body.  YAML: `mass` [kg],
  `inertia` (scalar or [I0,I1,I2]; default = uniform solid of the shape),
  `free_trans`/`free_rot` 0/1 masks (default all free).  The tally runs
  for prescribed bodies too — the printed F/T is the gas force, useful
  for drag measurements; the kick just skips mass <= 0.
- Pre-pass (`contact_fixup(0)`): `level < -tol` -> project to surface;
  `|level| <= tol` + inward relative velocity -> immediate reflect.  Both
  are the t=0 contacts ray_entry cannot see.
- init/emit cull particles born inside a body via `inside_any_body`.
- `root_tol = geom_tol/|seg|` with `geom_tol = 1e-6 * min(dx)` — metre-
  scale positions in float need a physical, not absolute-eps, tolerance.
- YAML: `surfaces:` sequence of {type, center, radius|axes,
  quaternion|angle, T, alpha, vel, omega, mass, inertia, free_trans,
  free_rot, restitution, friction}.  `vel` is the centre-of-mass
  velocity [m/s], `omega` the world-frame angular velocity [rad/s];
  `mass > 0` makes the body free.
- Body-body / body-wall contacts (round shapes only — `Sphere` 3-D,
  `Circle` measured in the xy plane; ellipse/ellipsoid deferred):
  `advance_bodies` ends with a contact pass on the replicated table —
  pairwise `surf::contact_pair`/`resolve_pair` (with optional
  `period[3]` minimum-image wrapping across periodic boundaries and
  radius-along-normal levers so box-seam contacts never pick up a
  box-length lever arm; restitution impulse along the normal + `mu`
  tangential slip damping that spins the body, then inverse-mass-
  weighted de-penetration) and `contact_wall`/`resolve_wall` against
  `is_wall` faces only (inlet/outlet/periodic let the body leave/wrap).
  2-D z-extruded shapes (`circle`/`ellipse`) zero `lever[2]` in `k_move`
  and default to `free_trans = [1,1,0]`, `free_rot = [0,0,1]`.  Impulses go through `surf::apply_impulse`
  (`lever x J` into `omega`, DOF masks gate every direction); static
  bodies have inv-mass 0 and act as immovable constraints.  YAML knobs
  per surface: `restitution` e in [0,1] (default 0.9, pair uses
  sqrt(eA*eB)) and `friction` beta in [0,1] (default 0.3, pair uses
  min).  All contact math is deterministic host code, so the replicated
  body state stays consistent across ranks without communication.
- STL surfaces (`type: stl`, `surf/stl_mesh.hpp`): route C — the SDF
  decides inside/outside everywhere (level_set/project/volume), while
  particle-surface hits use the exact triangle lists AND return the hit
  triangle's exact outward geometric normal (`ray_entry_stl` -> `hit_nrm`,
  used directly in `k_move` so sharp edges are not smeared by SDF finite
  differences).  `build_sdf(load_stl(file), sdf_dx)` makes a node-centred
  SDF on the body-local AABB (1-voxel pad, symmetric 4x4x4 voxel distance
  stencil `[i-2..i+1]`) + per-voxel CSR triangle lists; sign is +x ray
  parity with an irrational `O(1e-5*dx)` ray-origin micro-shift, adaptive
  jitter slope `< 0.2/mx[0]`, and a symmetric 4x4 slab scan from
  `a = max(0, i-1)`.  NEVER use a fixed dimensional `|det| < 1e-12` guard
  in `tri_hit`/`tri_hit_uv`: `det = d . (e1 x e2)` has units of `L^3`
  (~1e-14 m^3 on mm-scale meshes with um-scale steps, which once rejected
  every triangle hit and silently fell back to coarse SDF bisection);
  use the dimensionless `det*det <= 1e-16 * |e1|^2 * |d x e2|^2` check.
  Free stl bodies need explicit `inertia`; `sdf_dx` defaults to
  `0.5 * min_dx`.
- Cut-cell flow volume (`sc_.flow_frac`, `k_flow_frac`): 4x4x4 (64)
  sub-point sampling per gas cell via `inside_any_body` (includes
  periodic images); recomputed after any body move.  `k_collide`,
  `k_macro`, and `k_pp_cellstate` floor `flow_frac` at `1/64` whenever a
  cell actually contains particles (`N > 0`), so shallow cut corners
  where all 64 sub-points fall inside the body never skip collisions or
  zero out macroscopic fields.  When adding a new per-cell device buffer
  also add its bytes to `cell_bytes` in `allocate()` — the arena budget
  undercounts otherwise and `carve` throws std::bad_alloc at larger grids.
- Internal conduction (`cond_mesh:` surface key, `surf/cond_mesh.hpp`):
  a body-fitted Gmsh mesh (.msh v2.2/v4 ASCII; 3-D = type-4 tets +
  type-2 boundary tris; 2-D planar = type-2 tris + type-1 boundary
  edges, auto-detected; coords in the body-local material frame
  relative to `center`) fills the solid; P1 FEM lumped mass + CSR
  stiffness are assembled once (`assemble_cond`, requires
  `kappa`/`rho`/`cp` > 0).  2-D meshes conduct per unit depth scaled
  by `cond_extrude` (default = domain z extent).  `assemble_cond`
  compacts out nodes not referenced by any element — Gmsh entity
  nodes (arc centres/endpoints) would otherwise get zero lumped mass
  and singular the Jacobi solve (whole field -> NaN).
  `k_move` hits locate the containing boundary face via a 3x3x3
  face-bucket voxel scan (`surf::cond_face_at`, point projected for
  barycentric weights — no DSMC-triangle/FEM-face mapping needed, works
  for analytic shapes too), emit at the interpolated nodal `T_s`, and
  deposit the net wall-frame energy `0.5*pm*(|v0-vw|^2 - |v1-vw|^2)`
  onto the face's 3 nodes (double `cond_q` ledger).  Every
  `run.cond_every` steps `update_conduction()` D2Hs the ledger,
  MPI_Allreduce SUMs it (unconditional cadence on the replicated table
  — collective-safe), runs one backward-Euler CG step
  `(M/dt + K) T = (M/dt) T + q/dt` on the host mirror `cond_host_T_`,
  and uploads `cond_T`.  `cond_every: 0` = one quasi-static solve at
  the last step.  Bodies without `cond_mesh` keep the scalar-`T`
  isothermal path exactly.  Pick `cond_every` so each boundary face
  sees enough hits (>=1e2-1e3) AND `cond_every*dt << tau_cond =
  rho*cp*L^2/kappa`.  Generate meshes with `tools/make_cond_sphere.sh`
  (needs `Surface Loop`/`Volume` or gmsh only meshes the surface);
  smoke case: `examples/cond_sphere3d.yaml`.

## Point particles (src/pp/, SPARTA fix point/particle port)

- UNRESOLVED two-phase coupling (Shin et al. 2024): grains feel the gas
  through analytic drag (Singh 2022 correlation by default, or a
  Cd(speed-ratio) `drag_table`) + gravity, and return momentum/energy to
  the gas as a mean-field cell source.  NOT geometric — gas particles
  never collide with them; resolved finite-size grains stay on
  `surfaces:`.
- Performance architecture:
  - Device-resident fast path (`pp_dev_mode_`, `Ops::pp_step_device`):
    on single-rank non-DEM analytic-model runs (`shock_dust` etc.),
    `sc_.pp_pts` stays on the GPU across steps; `k_pp_cellstate` ->
    optional `k_pp_ema` -> `k_pp_integrate` (atomicAdd into
    `sc_.pp_cell_buf[5*c]`) -> `k_pp_feedback_cell` execute
    asynchronously on device with zero PCIe round-trips or stream syncs,
    syncing back via `sync_pp_to_host()` only when diagnostics or
    traj/HDF5 dumps are due.
  - Host path (`pp::Sys::couple` / `compute_dem_forces` / `migrate`):
    uses persistent O(1) cell-indexed flat arrays (`cell_slot_`,
    `ema_vec_`, `dep_slot_`, `dep_out_`, `cell_seen_`), flat CSR spatial
    bins with `binsize = 4*max_r` (3x3x3 bin scan), linear sorted merge
    for Verlet neighbor-list `delta_t` carryover, and in-place
    single-rank compaction in `migrate()` — zero heap or `unordered_map`
    allocations in the coupling hot path.
- Per-coupling-step pipeline in `Solver::pp_step` (runs AFTER
  sort+collide, needs the sorted array + `sc_.cell_off`):
  `k_pp_cellstate` (1 thread/cell, two-pass moments + Wilke/VSS
  transport, uses `flow_frac` for the cell volume) -> `k_pp_gather` of
  touched cells only -> host `couple()` over `dt_eff = every*dt`
  (EMA-smoothed state if `smooth>1`, sub-segment walk with outflow
  kill / wall clamp / periodic wrap / specular surf bounce via
  `surf::to_local` + level set + bisection) -> `k_pp_feedback` ->
  `migrate()`.
- Feedback = SPARTA Eq.(14)-(21): cell bulk shift `du = fnum_s*F*dt /
  m_cell`, then peculiar-velocity rescale `phi = sqrt(1+de_th/etr)`
  when |de_th| <= 1e-4*etr else scale-from-zero on total KE (single-
  particle / huge-demand cells), `e_rot *= rotfac`.  Deposits are
  merged per cell on the host so each cell is touched once.
- `fnum_s` semantics: REAL grains per tracked point particle — the
  deposit is multiplied by fnum_s before being applied to the gas.
  Sanity bound: fnum_s * m_grain * N_pp must stay small vs the gas mass
  in the domain (fnum_s=1e8 on 4 grains in the pp_drag box once kicked
  cells to 1e7 m/s — check solid/gas mass ratio before scaling up).
- YAML `point_particles:` {file, every, feedback, drag: singh|table,
  drag_table, temperature, heat: gss|table|off, heat_table, dem, kn,
  kt, gn, gt, mu, fnum_s, gravity, smooth, sigma, surf, surf_e, max_pp,
  traj, traj_every, h5_prefix, h5_every}; file rows are
  `id type x y z vx vy vz d T rho cp`.  `pc.on` must be set explicitly
  when filling `pp::Config` — the flag defaults false and silently
  disables the coupling loop.
- Diagnostics: `pp | N=.. |p|=.. KE=.. Eth=.. cum|imp|=.. cumQ=..` line
  under the step line; `cum|imp|` and `cumQ` are the total applied
  interphase impulse and heat transfer (real units, `fnum_s` folded in).
- GSS heat transfer + particle T evolution (`gss_heat_rate`): Sherman
  harmonic interpolation between Ozawa/Whitaker/Huang continuum $Q_{cm}$
  and multi-species Gallis free-molecular $Q_{fm}$ using `CellState::kappa`
  and `CellState::nrho[k]`; evolves `p.temp += dt * Q / (m * cp)` and
  books `d.dint = Q * used` into the cell feedback ledger so gas
  translational + rotational reservoirs absorb `-fnum_s * dint`.
- DEM soft-sphere contacts (`compute_dem_forces`): LSD linear spring-
  dashpot (`kn`, `kt`, `gn`, `gt`, stability-capped at `m_eff / dt_eff`)
  with tangential displacement history `delta_t` projected onto the
  contact plane and Coulomb cone `|ft| <= mu * fn` for both particle-
  particle and particle-wall (`is_wall`) contacts.  Uses a persistent
  CSR Verlet neighbor list (`DemNbPair`, rebuilt when any grain moves
  `> skin/2`) for local pairs and MPI `Allgather`+`Alltoallv` halo
  ghosts + `ContactHistoryUpdate` sync for cross-rank contacts.
- HDF5 + XDMF point-particle dump (`dump_h5`): gathers active grains
  onto rank 0 sorted by `id` and writes `<h5_prefix>_<step:06d>.{h5,xdmf}`
  with 12 datasets (`id`, `type`, `coords`, `velocity`, `omega`,
  `dem_force`, `dem_torque`, `diameter`, `mass`, `temperature`,
  `rho_material`, `cp`) matching SPARTA `dump point_particle_hdf5`.

## Isothermal bath (thermostat:)

- MD-style global peculiar-velocity thermostat for driven/forced runs
  (injected energy heats the gas; the bath removes it so T stays at T0
  instead of drifting the Mach number).  Runs in the same sorted-array
  window as pp coupling, after `pp_step`.
- `k_th_state` (1 thread/cell): mass-weighted bulk u -> `th_u[3*nc]`,
  then peculiar-energy sum `S = sum_c n_c/(n_c-1) * sum_p m|v-u|^2` —
  the n/(n-1) Bessel correction removes the sample-mean bias (u is
  estimated from the same n particles; cells with n<2 contribute no
  measurable peculiar energy).  Also sums E_rot / Z_rot into
  `th_acc[4]` for the internal-mode factor.
- `MPI_Allreduce` of {N,S,ER,ZR} over MPI_COMM_WORLD -> ONE global
  factor.  Global, not per-cell: a per-cell pin would erase the real
  temperature fluctuations (the k^2 thermal tail lives in exactly those
  fluctuations).
- `k_th_apply` (1 thread/sorted particle, cell via `cell_id_s`):
  `v = u + lam*(v-u)` — per-cell momentum and bulk KE are preserved
  EXACTLY by construction; `e_rot/e_vib *= r_int` (linear energy
  factor, not lam^2).
- `type: rescale` => lam = sqrt(T0/Tbar) (pins exactly);
  `type: berendsen` => lam = sqrt(1 + dt_eff/tau * (T0/Tbar - 1)),
  gentler, needed when T fluctuations are the observable.
- Energy bookkeeping: the removed heat uses the UNCORRECTED sum
  `th_erm_ += 0.5*(lam^2-1)*S_raw*fn + (r_int-1)*ER*fn` — the Bessel-
  corrected S_corr (th_acc[1]) is for the T estimate only; booking it
  directly double-counts the removal by ~2*n/(n-1) (S is sum m|c|^2 =
  2*KE).  At statistical stationarity P_th = dE_rm/dt equals the
  forcing injection = dissipation rate — printed in diagnostics, use
  it as the dissipation measurement and a conservation check.
- YAML `thermostat:` {T0 (default gas.t0), type: rescale|berendsen,
  tau [s], every}.  Smoke: examples/tgv_thermostat.yaml.
- Test gotcha: WithinRel margins are eps*|target| — on ~1e-20 sums
  (e_rot reservoirs) that is below float ULP, so normalise sums to
  O(1) before matching.

## Velocity forcing (forcing:)

- Physical-space mode-sum forcing for driven / statistically
  stationary turbulence (Bassenne 2016 constant-energetics):
  `F(x) = sum_i e_i cos(k_i . x + phi_i)`, `v_p += A*dt_eff*F(x_p)`.
  F is analytic in x — evaluated per particle in `k_force_kick`,
  no sorted order, no grid interpolation, and it does NOT amplify
  cell sampling noise (unlike `f ~ u_cell` linear forcing).
- `src/fc/forcing.hpp`: `build_modes` draws `nmodes` wavevectors
  commensurate with the periodic box (integer harmonics of
  k0 = 2*pi/L_min) inside the shell [kmin,kmax]*k0, picks
  solenoidal (e perp k) vs dilatational (e || k) polarization by
  fraction `chi`, random phase phi in [0,2pi).  Table is replicated
  on every rank from the same seed (identical mode sets).
- Constant energetics: the kick measures {M, Q=sum m v.F,
  R=sum m F^2} with pre-kick v; next-step amplitude solves
  `A*Q + (dt_eff/2)*R*A^2 = eps*M` (`fc::solve_A`, guarded against
  Q<=0 / R=0 cold start via the Q=0 root; `amax` is a hard cap).
  A lags the measurement by one coupling step — injection converges
  to eps*M on average, not per step.  `fc_ein_` books the exact
  increment `A*dt*Q + 0.5*A^2*dt^2*R` (measured Q,R, so the ledger
  is exact regardless of the lag).
- OU phase decorrelation: `fc::ou_advance` drifts every phi by
  `sqrt(2*dt_eff/tau)*N(0,1)` on host each coupling step (tau=0
  keeps static phases); the ~KB table is re-uploaded — cheap.
- Pipeline: `collide -> pp_step -> thermo_step -> force_step`
  (forcing AFTER the bath so the kick's coherent energy is not
  immediately rescaled; the bath sees the injected heat one
  coupling step later).  Kick kernel: block-shared reduction of
  {M,Q,R}, one atomicAdd set per block; `force_step` does
  memcpy + Allreduce{4} — unconditional, all ranks.
- Momentum: commensurate modes integrate to exactly zero over the
  box; the discrete particle sample leaves ~|F|rms/sqrt(N) residual,
  negligible at production ppc.
- Pair with `thermostat:` — forcing without a bath warns at start-up
  (T drifts, no stationary state).  At stationarity:
  P_in = eps*M = |P_th| = dissipation.
- Tripping schedule: `window: [t0,t1]` gates the kick by step index
  (`t1=-1` open-ended), `ramp` [steps] puts a linear edge on both
  window ends (fc::envelope, pure function of step).  Outside the
  window force_step() is a full no-op AND the lagged amplitude
  resets to 0 — the field cannot linger past t1, which is exactly
  what a tripping experiment needs (trip on -> withdraw -> check
  self-sustainment).  eps is scaled by the envelope inside solve_A.
- Streak-mode tripping: `stripes: n` appends ONE deterministic mode
  k=(0,0,n*2pi/Lz), e=(1,0,0), phi=0 AFTER the nmodes cap — a
  Schoppa-Hussain spanwise force that manufactures high/low-speed
  streaks directly (div-free since dFx/dx=0, zero spanwise-mean
  momentum, orthogonal to the body_force drive).  The wave table
  uses GLOBAL bounds (glo/ghi) — a load-balanced non-uniform cut
  must not change it.
- YAML `forcing:` {nmodes, kmin, kmax (units of k0=2*pi/L_min),
  chi in [0,1], eps [m^2/s^3 per unit mass], tau [s] (0=static),
  amax [m/s^2] (0=off), every, seed, window: [t0,t1], ramp,
  stripes}.  Smoke:
  examples/hit_forced.yaml (HIT from rest, solenoidal shell).

## GPU-native octree/quadtree AMR (amr:, src/mesh/octree_grid.hpp)

- Two-level "Root Cartesian Block + Flat Arena Octree/Quadtree":
  Level-0 cells are the `g.n_cells` cells of the local Cartesian block
  `Grid` (so `k_move`, `k_mark`, `k_pack`, and MPI domain decomposition
  are 100% unchanged).  When `g.n_global[2] == 1` with periodic z, AMR
  runs as a 2-D quadtree (`K=4`, z unsplit); otherwise as a 3-D octree
  (`K=8`).
- Flat tree pool `sc_.amr_nodes[max_nodes]` (32-bit `Index`):
  `amr_nodes[u] < 0` is a leaf with `leaf_id = ~amr_nodes[u]` in
  `[0, amr_n_leaves)`; `amr_nodes[u] >= 0` is an internal node whose
  `K` children sit contiguously at `amr_nodes[amr_nodes[u] + oct]`.
  `locate_amr()` maps `x` to the root cell in O(1) and shifts the
  fractional coords by 1 bit per level — no bounding-box tests, no warp
  divergence on sorted particles.
- Zero-overhead integration with collision/sampling: `k_flow_frac_amr`
  stores `flow_frac[leaf_id] = cut_frac * 2^(-D * level)` (ratio to the
  Level-0 root cell volume `g.cell_vol`), so `k_collide`, `k_sample`,
  and `k_th_state` run on `amr_n_leaves` leaves with zero kernel changes.
- 100% GPU-native adaptation (`Ops::amr_adapt`): all buffers
  (`amr_nodes`, `amr_node_parent`, `amr_node_slot`, `amr_leaves{,_alt}`,
  `accum_alt`, `amr_action`, `amr_leaf_{cnt,off}`, `amr_node_{cnt,off}`)
  are pre-allocated once from the Arena at `allocate()` up to
  `max_cells` — zero runtime `cudaMalloc` and zero host tree rebuilds.
  `k_amr_decide` (boxes + immersed-surface band + local `dx/lambda_mfp`
  and `min_ppc`) -> `k_amr_resolve_siblings` -> `cub::DeviceScan::ExclusiveSum`
  -> `k_amr_rebuild` (carries over `sigcrmax`, restores parent/grandparent
  links on coarsening) -> `k_flow_frac_amr`.
- Output (`Ops::amr_macro_to_root`): folds adaptive leaf accumulators
  onto the `g.n_cells` root Cartesian grid before HDF5/XDMF write so
  existing structured post-processing scripts work unchanged.
  Leaf-resolved `amr_lo/dx/level/number_density/temperature_tr/velocity`
  datasets are ALSO written: single-rank runs append them into the main
  .h5; multi-rank runs write `<prefix>_rank{r}_<step:06d>.h5` per rank
  (serial HDF5, plus `amr_rank` + `amr_slab` = {i0[3], n_local[3]}) —
  see analysis/ellipse_amr_bal4.py for merging/rank-map plotting.
- YAML `amr:` {max_level (1..6), max_cells (0=auto 8*n_root), every
  (0=static at t=0), surf_level, surf_band, kn_split, kn_merge, min_ppc,
  boxes: [{lo, hi, level}]}.

## Dynamic load balancing (balance:, src/parallel/balance.hpp)

- Phase A — non-uniform Cartesian product cuts.  The MPI topology stays
  `dims[0] x dims[1] x dims[2]` contiguous blocks (one neighbour per
  face, so `migrate()`/`exchange_axis`/NCCL routes are untouched); only
  the per-axis cut tables `cuts_[d][0..dims[d]]` move.  `Grid.i0/n_local/
  lo/hi` are rebuilt by `Solver::apply_bounds()`; `pp::Sys::owner_of`
  resolves owners via the same cut tables (never assume uniform
  base/rem partitioning — always go through the cut tables).
- Tick: evaluated at output steps at/after `balance.every` (so a
  repartition never truncates a sampling window — `write_output` already
  reset `accum`/`nsamp_`).  On a tick: `k_axis_weights` sums
  `cell_cnt + leaf_w` per active cell (leaf or root) into GLOBAL column
  weights on device -> one `MPI_Allreduce` (disjoint owned cells, so SUM
  is exact) -> `partition_axis` per axis (pure host, deterministic greedy
  with running-remainder target, unit-tested) -> if
  `I = w_max/w_mean > thresh` and any cut moved: `apply_bounds` -> reset
  cell-resident state -> `migrate_settled` re-homes particles through the
  ordinary per-axis path (loops to a fixed point for chain transfers).
- Weight model: `w_rank = n_particles + leaf_w * n_active_cells` — the
  same model used for the axis sums AND the printed `load: I=` factor.
- Buffer sizing: `balance.grow` caps each slab's axis width at
  `grow x` its initial uniform width (per-slab `bal_caps_`), so all
  root-cell arrays are allocated once at `n_cells_cap_`; a cut can never
  overflow a rank's allocation.  Infeasible-cap axes return empty and are
  skipped.  With `balance:` absent the caps equal the initial widths —
  zero memory overhead.
- State handling on repartition (documented Phase-A semantics):
  `accum`+`nsamp_` restart (sigcrmax transient is bounded by the 4N
  collide clamp); `flow_frac` recomputed; AMR re-seeded at root level +
  immediate geometric re-refinement (`amr_init` + up to `max_level`
  `amr_adapt` passes with `nsamp=0`); pp host tables + DEM bins re-seated
  via `Sys::update_partition` (device `pp_dev_mode_` is single-rank only
  and never coexists with balancing); th/fc cell buffers recompute from
  the sorted array each call.
- YAML `balance:` {every (>0, steps), thresh (>=1, default 1.25),
  grow (>=1, default 1.5), leaf_w (>=0, default 4.0)}.  Diagnostics print
  `load: I=..` each `diag_every`; a repartition prints the new cut
  tables.  Smoke case: `examples/balance4.yaml` (3-rank channel, ellipsoid
  inside the middle slab + Ma5 inlet front).  NOTE: 4+ node-local ranks
  sharing this box's 2 GPUs hang on MPI/GPU contention independent of
  balancing — validate larger rank counts on school-pc.

## Visualization / plotting conventions

- **Colormap (MANDATORY)**: All 2-D contour, slice, heatmap, and field
  colorbars MUST uniformly use ParaView's **`Rainbow Desaturated`**
  colormap (never mix `viridis`, `inferno`, `plasma`, `coolwarm`,
  `magma`, `YlGnBu`, etc. unless the user explicitly asks otherwise).
  In Matplotlib, construct it via `LinearSegmentedColormap.from_list`
  using the exact ParaView `Rainbow Desaturated` 8-stop RGB control
  points:
  `[(0.000, (0.278431, 0.278431, 0.858824)), (0.143, (0.000000, 0.000000, 0.360784)), (0.285, (0.000000, 1.000000, 1.000000)), (0.429, (0.000000, 0.501961, 0.000000)), (0.571, (1.000000, 1.000000, 0.000000)), (0.714, (1.000000, 0.380392, 0.000000)), (0.857, (0.419608, 0.000000, 0.000000)), (1.000, (0.878431, 0.301961, 0.301961))]`.

## Layout

```
src/core/      types.hpp (Vec/Real/VReal/DSMC_HD), concepts, arena
src/mesh/      structured_grid.hpp (local block, phys_face/wrap_face)
src/particle/  particle.hpp (AoS Particle POD), flags
src/gas/       species.hpp (SpeciesTable + presets), collision.hpp
               (VHS/VSS x Mono/LB policy product), ntc
src/bc/        boundary.hpp (BCKind, BCParams, face_axis/side)
src/surf/      analytic_body.hpp (quadric+stl bodies, SurfTable, surf::*)
               stl_mesh.hpp (STL parse, SDF builder, host only)
               cond_mesh.{hpp,cpp} (gmsh .msh parse, P1 FEM assembly,
               backward-Euler CG solve, boundary-face voxel grid)
src/device/    kernels.cu + device_ops.cuh (DeviceOps<Coll> facade)
src/parallel/  mpi_env, nccl_comm, route_table, exchange (hybrid)
src/io/        config (yaml), hdf5_writer, xdmf
src/pp/        pp_types.hpp (PointParticle/CellState/Deposit POD),
               point_particle.hpp (host Sys: load, EMA, drag, walk,
               migrate, traj) — unresolved two-phase coupling
src/fc/        forcing.hpp (Mode POD, wave-table build, OU phases,
               constant-energetics amplitude) — velocity forcing
src/solver.hpp src/main.cpp
tests/         Catch2 host+GPU; MPI tests in a separate binary
examples/      couette3d / advect3d / fourier3d / shock3d /
               sphere3d / cylinder3d / cyl_kn001_ma5 / sphere_kn001_ma5 /
               ellipse_kn001_ma5 / cylinder_couette / free_sphere /
               sphere_stl_ma5 + apollo_kn001_ma5 (STL bodies)
               + sphere.stl / apollo_cm.stl / gen_apollo_stl.py
               + pp_drag (point-particle coupling smoke)
               + tgv_thermostat (isothermal bath smoke)
               + hit_forced (forced HIT + thermostat smoke)
```
