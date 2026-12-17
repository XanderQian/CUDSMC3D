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
| `kr_a`, `kr_b`, `Ecut_factor` | Recombination law `kr_a T^kr_b` in m⁶/s and cutoff in units of D₂ |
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

## Numerical conventions

* The pair rate uses VHS for two monomers and geometric hard spheres
  otherwise. The 36 NTC budgets use the larger statistical weight of each
  bin pair. A step freezes membership, rejects deleted entries and admits
  new products to the next step. Clusters advance their RRK clocks before
  selected encounters and again for the remaining step time.
* For `kr_b > -1.5`, including argon, formation uses the total collision
  energy power law. For steeper exponents the model uses the normalized
  low-energy cutoff. The third body is always a distinct monomer.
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

Run `./build/dsmc_tests '[cluster]'` for the GPU validation suite. The
growth test runs matched ensembles of 256 boxes with 40,000 initial
monomers per box for 12,000 steps. Allow about 6 GiB of free GPU memory.
It compares the example's weight table against uniform weighting at each
microsecond and over the preceding 100 ns. The smaller `[cluster-smoke]`
selection is intended for Compute Sanitizer.
