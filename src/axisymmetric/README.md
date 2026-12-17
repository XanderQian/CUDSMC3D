# Axisymmetric DSMC

Run `./build/dsmc examples/axisym_freejet_ar.yaml` for the sonic-plane
approximation to [Bykov et al. (2024), Table I, Case 4](https://doi.org/10.1063/5.0222569).
The example imposes the sonic state at the exit of a 386 µm orifice.
It omits the reservoir and 50 µm plate modeled in the paper. The first
output window includes startup into vacuum. Use the second for analysis.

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

## Optional solid nozzle

This root-level block places a stationary linear bore from x_min to
x_end with a solid outer region and an exposed downstream lip.

```yaml
nozzle:
  x_end: 0.001
  r_in: 0.000193
  r_out: 0.0005
  wall: diffuse
  T_wall: 295
```

Equal radii give a cylinder. Use `wall: specular` for a mirror. The
quadratic intersection includes azimuthal motion. Flow volumes integrate
the open annulus exactly, including partial cells. Small cut cells can
require shorter steps. Cartesian immersed bodies, AMR, point particles,
TGV, body and mode forcing, and the thermostat are unsupported here.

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
the two long free-jet tests.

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
