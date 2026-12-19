# Axisymmetric DSMC

[Bykov et al. (2024), Case 4](https://doi.org/10.1063/5.0222569) has two examples.
Run `./build/dsmc examples/bykov_case4_reservoir.yaml` for the full source,
50 µm plate and 120R × 30R expansion chamber. The orifice exit is at x=0.
The 512-PPC example samples 50–100 µs in its second output window.
`examples/axisym_freejet_ar.yaml` retains the sonic-plane approximation
with a prescribed inflow at the exit.

For A100, configure with `cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=80`
and run `cmake --build build`. CMake 3.22 and GCC 12 are sufficient with
a CUDA C++20 compiler and parallel HDF5. The host uses C++23. If Catch2 v3
is unavailable, CMake builds the solver alone. Use `-DBUILD_TESTING=OFF`
to explicitly omit tests.

Set `axisymmetric: true` at the root. Use `domain.cells: [nx, nr, 1]`
and start y at zero. The third dimension is a dummy output slab that
must contain z=0. Omit both z boundaries or make them periodic. Positions
are (x,r,0) and velocities are (axial, radial, azimuthal). Set y- to
`axis`, `symmetry` or `specular`. The outer cylinder accepts a wall or
outlet. Periodic x needs both faces. MPI partitions x only.

The option `radial_weight` defaults to true in this geometry. Ring j has
weight W = (j+1/2)/nr. The physical count per simulator is
`gas.fn * W * cwfac`, with cwfac=1 for ordinary gas. Setting
`radial_weight: false` gives W=1 everywhere. With `gas.fn: 0`, `run.ppc`
is the target initial population per full cell when weighted and the
mean population per cell when unweighted. An explicit fn sets the count
from n0 and volume. Use `gas.ic: vacuum` to start empty. Provide enough
capacity for radial and tier clones. The code fails on overflow.

An x inlet can use `inlet_r_min` and `inlet_r_max` in metres. The rest
of the face uses `outside: specular` (default) or `outside: diffuse` with
`T_wall` in kelvin (default 300). Both clipped inlet area and initial
fill are uniform in squared radius. Inlet times are uniform within the
step. Cluster wall accommodation uses the [cluster model](../cluster/README.md)
and the mass of the entire cluster.

## Finite plate or conical nozzle

The stationary solid occupies `x_start <= x <= x_end` outside the bore.
The bore radius varies linearly from `r_in` to `r_out`. Omitting `x_start`
puts the entrance on the left boundary and clips the inlet to the bore.
An interior entrance leaves the upstream flow open to the entire upstream
boundary unless a reservoir or inlet mask limits it.

```yaml
nozzle:
  x_start: -0.00005
  x_end: 0
  r_in: 0.000193
  r_out: 0.000193
  wall: diffuse
  T_wall: 295
```

Use two equal positive radii for an orifice plate, two zeros to seal it,
or unequal positive radii for a cone. The upstream face, bore and
downstream lip share a diffuse or specular wall law. Flight includes the
azimuthal velocity in both plane and quadratic intersection tests.
The wall law uses each cluster's full mass and `cluster.alpha_int` for
internal accommodation on diffuse contact.

## Compact upstream source

Combine an interior nozzle with the following entries. The example lists
the argon state at 13.3 kPa. Lengths are in metres.

```yaml
gas:
  species: {name: Ar, mass: 6.6335e-26}
  n0: 3.265474842824777e24
  t0: 295
  ic: reservoir
reservoir:
  h: 0.000579
boundaries:
  x+: {type: outlet}
  y-: {type: axis}
  y+: {type: outlet}
```

Choose `0 < h <= domain.hi[1]` and `h >= r_in`. The reservoir sets the
x− disk and the cylinder at r=h upstream of `x_start` to the same
zero-drift gas state. Omit `boundaries.x-` or give matching inlet values.
Particles crossing either port outward leave. `gas.ic: reservoir` fills
only the upstream cylinder at rest. `vacuum` starts empty and `uniform`
fills all open space, including the bore and downstream chamber.

For each species the incident flux is `n_k sqrt(k_B T0 / (2 π m_k))`.
The disk uses uniform squared radius in each annulus. The cylinder uses
uniform x on the local rank's intersection with the reservoir, area
`2 π h Δx` and the weight of the ring immediately inside h. The normal
speed follows the flux distribution and the two tangent velocities
are independent Gaussians. Both ports randomize entry time within a step.

The solver integrates open annuli through each cut cell, including cells
crossing both plate faces. For interior nozzles it numbers positive-volume
cells consecutively for sorting, collisions and sampling. It rebuilds
this mapping when the MPI cuts change. The output arrays retain the
rectangular shape with zero volume and zero density in solid cells.
Small cut cells can require shorter steps. Cartesian immersed bodies,
AMR, point particles, TGV, body and mode forcing, and the thermostat
are unsupported here.

## Collision and output conventions

Ordinary gas uses VHS or VSS and Larsen–Borgnakke exchange. For pure
monatomic gas without a nozzle or clusters, `run.collision_subcells: true`
uses up to 16 × 16 equal-volume x/r² subcells within a ring. The sort key
uses eight low bits for the subcell, limiting this option to 2²³ cells.
A warp divides the collision work according to occupancy. The normal
4N trial cap still applies. Check timestep, occupancy and grid convergence
for production work. Cluster runs use the eight size bins at cell
resolution. The third-body density includes tier-weighted entities and
the reacting third particle must be a distinct monomer.

HDF5 arrays have shape (1,nr,nx) with x fastest. The velocity field has
three components. Integrate densities against `cell_volume` in m³, without
an additional radial factor. The field `radial_weight` stores W. In
axisymmetric output `collisions` estimates physical encounters during the
window. The cluster event rates are in m⁻³ s⁻¹. Ordinary gas also provides
`T_x`, `T_r`, `T_theta` and `energy_density`. Use `[axisymmetric-smoke]`
for short device tests or `[axisymmetric]` for the full suite including
the long free-jet tests.

For interior nozzles with clusters, `n_dimer` measures size 2 separately.
`nbin_1` combines dimers and trimers. The regional mole fraction X₂ is
`sum(n_dimer * cell_volume) / sum(number_density * cell_volume)`.
Run `./build/dsmc_tests '[reservoir]'` for the plate, inflow, equilibrium
and full-domain Case 4 tests. The V100 regression uses 990 × 240 cells
and 256 PPC. It interpolates the two slices bracketing the exit and
compares x/d intervals 24–40 and 40–56 in a cone r/x < 0.1. The test
prints two additional cone widths to expose sampling sensitivity.
Check grid, timestep, weighting and statistical convergence, including
the `n_rpdim_clip` counter, before interpreting a comparison with
the paper's axial values.

## Free-jet validation

The pure-gas test uses a separate 133 kPa stagnation state for the
[Ashkenas–Sherman comparison, Eq. 2.4](https://www.research-collection.ethz.ch/server/api/core/bitstreams/621dee31-39f1-470b-a86f-c3f69fbde0da/content#page=53).
Both weights use 40 cells per diameter in each direction. The unweighted
run can require over 4 GiB of device memory. Run the test with

```sh
./build/dsmc_tests 'Axisymmetric sonic Ar jet against Ashkenas-Sherman'
```

At each x slice the test estimates the on-axis density, axial velocity
and translational temperature independently from the simulated field.
The radial slope of each scalar vanishes on the axis. A least-squares
fit of `a + b (r/x)^2` gives the intercept `a`. Density uses ring volumes
as weights, and velocity and temperature use the number of molecules.
The fit covers r/x < 1/6, one orifice radius at the first station x=3d.
The test computes Mach from the fitted axial velocity and temperature.
It averages the computed and analytical profiles over identical axial
intervals of width d centered on x/d = 3 through 15.

The 5% checks apply to the intercept estimates. The test also prints
values for r/x < 1/12 and for the first ring alone to show sensitivity
to the estimator and sparse sampling. Check both before interpreting
the comparison as evidence of pointwise convergence.
