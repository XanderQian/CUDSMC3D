# Microscopic cluster kinetics

Run `./build/dsmc examples/cluster_ar.yaml` for a closed argon box. Omitting
`cluster` or setting `cluster: {enabled: false}` selects the original solver.
An empty map enables uniform-weight argon with all five processes active.
Use a single monatomic species. Supplied gas properties also drive the inlet
and initial Maxwellians. Explicit cluster values take priority.

## Input

| YAML keys under `cluster` | Meaning |
| --- | --- |
| `m1`, `d_ref`, `T_ref`, `omega`, `r0` | Monomer mass, VHS parameters and condensed radius in SI units |
| `D2_K`, `Einf_K` | Binding energies divided by Boltzmann's constant, in K |
| `kr_a`, `kr_b` | Recombination law `kr_a T^kr_b` in m⁶/s |
| `nucleation_kernel` | `tce` (default), `cutoff` or `regularized` |
| `Ecut_factor`, `ereg_factor` | Positive cutoff and regularization energies in units of D₂, default 2 and 1 |
| `csd_stations` | Optional list of cylindrical observation slabs |
| `r_eq`, `nu2`, `diss_gamma` | Bound dimer separation in m, oscillator frequency in Hz and dissociation exponent |
| `nu0`, `Zc`, `Ps0`, `alpha_s`, `Pcoal` | RRK frequency in Hz, LB collision number, sticking prefactor and exponent, coalescence probability |
| `alpha_int`, `ema_alpha` | Internal accommodation probability on a diffuse reflection and temperature smoothing factor |
| `nucleation`, `sticking`, `heat_transfer`, `dimer_dissoc`, `evaporation`, `coalescence` | Independent boolean process switches |
| `max_size` | Upper size for growth, 0 for unlimited, 2 for a dimer-only study |
| `tiered`, `tier_weights`, `tier_hyst`, `uniform_weight` | Statistical resolution controls |

The default constants are in [model.hpp](model.hpp). The eight size bins
start at 1, 2, 4, 16, 64, 256, 1024 and 4096. Setting `tiered: true` selects
the SPARTA weights `[1,.1,.1,.01,.01,.001,.001,.001]`. An explicit table
enables tiering unless overridden. It must start at one and remain positive
and non-increasing. `uniform_weight: true` overrides either setting.
Each particle represents `gas.fn * cwfac` physical entities. A promotion
clones with stochastic rounding. A demotion uses roulette below the
hysteresis threshold. The default band is 25%. Monomers always return to
unit weight. Allow capacity for clones and evaporation products.

## Formation kernels

The default `tce` uses the original energy power law for `kr_b > -1.5`
and the original tabulated cutoff otherwise. Both explicit alternatives
use the cell EMA temperature and total tier-weighted entity density.
Before any tier boost their equilibrium mean probability is
`2 kr(T) n_tot / mean11(T)`.

* `cutoff` accepts only `Er < Ecut_factor D₂`. The GPU divides the mean
  probability by the Gamma CDF at `Ecut_factor D2_K / T`, shape
  `2.5 - omega`. This works on either side of the power-law integrability
  limit.
* `regularized` weights the mean by `(1 + Er / (ereg_factor D₂))^chi`,
  where `chi = kr_b + omega - 1`, divided by its VHS collision average.
  [Regularization](regularization.hpp) integrates this average in log
  energy at startup. The GPU evaluates the integrated Taylor series on
  the panel containing the EMA temperature. Only this kernel needs the
  32 KiB coefficient table.

The third body is a distinct monomer. For the two new kernels, a
uniform spectator can leave newly formed dimers too energetic. After a
pair passes its probability test, the solver draws eight candidate
monomers with replacement and selects one by importance sampling the
reverse dissociation energy split at the accepted pair energy. This
approximates the reverse conditional distribution without vetoing the
formation. The selected triplet undergoes the same conservative recoil
as in legacy TCE.

The raw probability includes division by the dimer tier weight. At
112.5 K and 1.25 × 10²⁶ m⁻³, the default regularization has a zero-energy
limit of about 0.0301 at unit weight and 0.301 at weight 0.1. To keep the
peak below 0.2 in that tiered throat test, use `ereg_factor: 4` or the
default cutoff. Always inspect both saturation diagnostics as density
and temperature vary.

## Numerical conventions

* The pair rate uses VHS for two monomers and geometric hard spheres
  otherwise. The 36 NTC budgets use the larger statistical weight of each
  bin pair. A step freezes membership, rejects deleted entries and admits
  new products to the next step. Clusters advance their RRK clocks before
  selected encounters and again for the remaining step time.
* Dissociation competes before sticking. The energy-dependent shape is
  normalized against the collision-weighted bound oscillator distribution
  to give `kr/Keq`. The GPU interpolates this factor on a log-temperature
  table. If the reactive rate exceeds the geometric rate, the excess
  contributes only dissociations. Disabling dissociation, evaporation
  and nucleation permits the continuous LB equipartition test.
* A configured thermostat rescales monomer peculiar velocities about their
  global mean. Uniform body acceleration, immersed walls, migration and
  load balancing are supported. The parser rejects combinations with
  octree AMR, unresolved point particles or mode-sum forcing.

## Diagnostics

HDF5 cell densities and rates use m⁻³ and m⁻³ s⁻¹. Rates integrate all steps
in the output window. Other fields use `sample_every` and ratios of summed
moments. `n_atom` counts all atoms, `n_clu` counts clusters, and `g` is the
fraction of atoms bound in clusters. `N_ave` excludes monomers and
`R30 = r0 cbrt(N_ave)` is in m. `T_gas` uses monomer peculiar velocities
with a mixture fallback. `T_clu` uses internal degrees of freedom.
`energy_density` is generalized energy in J/m³ including negative binding.

HDF5 root attributes and XDMF Information entries give the global running
`max_rpdim` and `n_rpdim_clip`. Saturation is counted after multiplying by
the tier boost and before capping probability at one. The Ar power law
can saturate at low relative energies even at unit weight. The example
keeps the first two weights at one and splits from N=4, so tiering adds
no boost to that probability. Compare against uniform weighting when
changing the table. The tiered scheme conserves in expectation.

## Optical output and observation stations

Every cluster output includes `rayleigh_clu_m2`, the sampled sum of
`W N²` over clusters of size N ≥ 2 divided by flow volume, and
`rayleigh_m2 = rayleigh_clu_m2 + n_mon`. W includes the base particle
weight, tier and any radial weight. These fields use particle sizes
directly, independently of histogram resolution. HDF5 attributes
`origin` and `spacing` give the mesh in x,y,z order.

```yaml
cluster:
  nucleation_kernel: regularized
  ereg_factor: 1.0
  csd_stations:
    - {name: z1D, x: 0.000726, dx: 0.00005, r_max: 0.00025, r_bins: 4}
```

Each station covers `[x-dx/2, x+dx/2)` in metres with equal radial
widths from zero to `r_max` (`r_bins` defaults to one). The GPU samples
particle positions on the same steps as the cell moments. No stations
means no histogram allocation, launch or reduction. Each output window
starts with empty histograms. In axisymmetry, volumes account for the
nozzle and reservoir. In 3D, the axis passes through the transverse
box centre and the geometric annuli are clipped to the global box.
These 3D station volumes include any immersed solids.

`/csd/<name>` has attributes `x`, `dx`, `sample_count` and datasets
`radial_edges` (m), `volume` (m³ per annulus), `size_edges` and
`f[radial_bin, size_bin]`. Each f is a number density in m⁻³ integrated
over the size bin. Sum across sizes to get the total entity density.
Bins are left-closed, with unit bins for 1–32, eight logarithmic
intervals per doubling above that and an open last bin for N ≥ 65536.

```bash
python tools/optical_diag.py --self-test
python tools/optical_diag.py jet_000200.h5 -o optics.npz --station z1D \
    --csv sizes.csv --plot sizes.png
```

The tool projects axisymmetric cell-centre values with a piecewise
linear interpolant, held constant across the innermost and outermost
half cells. The NPZ includes `abel_n_atom` and `abel_rayleigh_m2` in
m⁻² as functions of x and nonnegative impact parameter y. Multiply by
the experimental phase and scattering constants for calibrated signals.
`D_p` is the cluster-only ratio ⟨N²⟩/⟨N⟩² on x,r, with NaN where no
clusters were sampled. The optional station arrays use the prefix `csd_`.

## Validation

Run `./build/dsmc_tests '[cluster]'` for the GPU validation suite. The
growth test runs matched ensembles of 256 boxes with 40,000 initial
monomers per box for 12,000 steps. Allow about 6 GiB of free GPU memory.
It compares the example's weight table against uniform weighting at each
microsecond and over the preceding 100 ns. The smaller `[cluster-smoke]`
selection is intended for Compute Sanitizer.

Run the known polydisperse mixture on two ranks with
`mpirun -n 2 --mca opal_cuda_support 1 ./build/dsmc_tests '[cluster-optics]' --order decl --rng-seed 1234`.
