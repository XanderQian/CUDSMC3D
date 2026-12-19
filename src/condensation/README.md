# Microscopic cluster kinetics

Run `./build/dsmc examples/cluster_ar.yaml` for a closed argon box. Omitting
`cluster` or setting `cluster: {enabled: false}` selects the original solver.
An empty map enables uniform-weight argon with all five processes active.
For a periodic Ar–He box with the reversible small-cluster reactions, run
`./build/dsmc examples/cluster_ar_he.yaml`. The gas can contain up to eight
species. Exactly one monatomic species condenses. Every other species is a
carrier, always with `csize = 1` and `cwfac = 1`.

## Input

| YAML keys under `cluster` | Meaning |
| --- | --- |
| `condensable_species` | Unique species name or zero-based index, default 0 |
| `carrier_efficiency` | Relative third-body activity of each carrier, default 1. Zero disables chemical participation and retains scattering and heat exchange |
| `three_body_max_size` | Largest **product** formed by a third body, default 2 (Model 2). Set e.g. 8 or 15 for Model 1 |
| `binding_model` | `drop` (default) or `bykov_table` (argon) |
| `phase_state` | Select the kinetic parameters from instantaneous internal temperature, default false |
| `sticking_model` | `exp` (default) or `zhong_table` |
| `r_offset` | Additive cluster radius in m, default 0. Eq. B2 uses 3.76e-10 |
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

## Mixture setup

```yaml
gas:
  species:
    - {name: He, frac: 0.5}
    - {name: Ar, frac: 0.5}
  n0: 2.e25
  t0: 60
cluster:
  condensable_species: Ar
  carrier_efficiency: 1
  three_body_max_size: 8
  nucleation_kernel: cutoff
  binding_model: bykov_table
  phase_state: true
  sticking_model: zhong_table
  r_offset: 3.76e-10
```

`gas.n0` and inlet `n_in` are **total** number densities. At fixed inlet
temperature and Ar partial pressure, double the pure-Ar density for a
50% Ar mixture. The initial population uses mole fractions. Inlets sample
each species in proportion to its incoming number flux.

The chosen species supplies `mass`, `d_ref`, `t_ref` and `omega` unless
overridden by `cluster.m1`, `d_ref`, `T_ref` and `omega`, respectively.
The solver uses the resulting values consistently for emission, walls,
collisions and moments. For compatibility, unselected pure Ar with no
mass override keeps the original cluster mass of 6.6335e-26 kg.
For Xe–He the Xe preset is available with clustering enabled. Ordinary
gas inputs continue to require explicit Xe properties. Supply the cluster material and
rate constants separately. The default binding and rate constants are
for argon. The Xe VHS data follow [Bird's gas parameters, Table A-1](https://www.research-collection.ethz.ch/server/api/core/bitstreams/ca2e8128-bec1-4ee6-948b-a9b5f3664367/content#page=99).

N₂ is available as `N2`. For a custom carrier such as CH₄ or D₂, specify
`name`, `mass`, `d_ref`, `t_ref`, `omega`, and the continuous internal
modes `zeta_rot`, `z_rot`, `zeta_vib`, `z_vib`. Set an absent mode's
degrees of freedom to zero. Serial Larsen–Borgnakke exchange uses the
pair's VHS shape 5/2 − ω_ab for monomers and the hard-sphere shape 2 for
cluster heat transfer. Monomer pairs use the exact reduced mass, arithmetic
mean diameter and viscosity index, and geometric mean reference temperature.
For an N-mer and a carrier of mass m and diameter d the reduced mass is
`N m1 m / (N m1 + m)` and the cross section is `π (r(N) + d/2)²`.
Migration carries the species and both mode mirrors with the particle,
together with FP64 velocity, total internal energy, size, tier and weight.

## Formation kernels

The default `tce` uses the original energy power law for `kr_b > -1.5`
and the original tabulated cutoff otherwise. Both explicit alternatives
use the cell EMA temperature. For the original single-species Model 2,
the density is the total tier-weighted entity density. Before any tier
boost their equilibrium mean probability is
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

The third body is a distinct monomer. In the original single-species
Model 2 with `cutoff` or `regularized`, a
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

## Reversible growth and carrier collisions

Mixtures and opt-in size, binding, phase, sticking or radius choices
use the operators in [kinetics.cuh](kinetics.cuh). The default single-gas
path keeps the original kernels and needs no mixture tables or extra
cell moments. See [Bykov, Fyodorov and Gorbachev (2024)](https://doi.org/10.1063/5.0222569)
for the reaction models and the argon tables.

* For 2 ≤ g ≤ `three_body_max_size`, `nucleation` enables
  A_(g−1) + A + M → A_g + M. The eligible density counts distinct live
  monomers, excluding the reactants. Carrier counts and selection weights
  include `carrier_efficiency`. The dimer kernel uses `kr_a T^kr_b`.
  To use Eq. 13 explicitly set `kr_a: 3.863e-43` and `kr_b: -0.504`.
  For g > 2 the multiplier is
  `[(r(1)+r(g−1))/(2 r(2))]² [2(g−1)/g]^(−kr_b)` (Eq. 14).
  The factor of two for identical reactants applies only to dimerization.
* `dimer_dissoc` enables the reverse collision throughout that same range.
  The concentration convention is **K_C,g = n_A n_(g−1) / n_g** in m⁻³.
  In particular, **K_eq = 1/K_C,2** in m³. For each spectator the forward
  and reverse thermal coefficients are K_t,g and K_t,g K_C,g times the
  same efficiency. Thus the spectator density cancels at equilibrium.
  The reverse sampler divides the forward energy density by the bound
  collision energy density and uses that same energy split for the
  products. The speed ratio `sqrt(π E_rel / (4 k_B T))` has unit Maxwell
  mean for any reduced mass. The chemical rates are independent of the
  geometric scattering cross section and of `Zc`.
* The NTC sampler adds reactive and scattering rates, then raises its
  majorant before testing a proposal. No raw formation ratio is clipped.
  A low-energy TCE encounter can generate a large subsequent trial budget.
  Use `cutoff` or `regularized` for bounded formation profiles with the
  default exponent. Check convergence with particle count and time step.
* For g above the threshold, pair sticking and RRK loss take over.
  Coalescence also requires the product to exceed the threshold.
  `max_size` independently caps growth. Carrier monomers can scatter,
  exchange energy or act as spectators. They never enter a bound product.

### Binding and phase

`bykov_table` uses the solid removal energies in Appendix A, Table II
through g = 15, including 1.22e-20 J for Ar₁₃. Eq. A3 with exponent 0.6
continues the sequence. The Ar₁₉ term equals the solid bulk value.
Above 20 the smooth tail preserves all earlier contributions to
`B(N) = sum(e_g, g=2..N)`. Association of sizes a and b releases
`B(a+b) − B(a) − B(b)`. Every reverse event pays the corresponding
difference. At uniform weight, reactions conserve each species' atom
count, momentum and `sum W (m v²/2 + E_int − B(N))`.

The phase is evaluated at the event from `2 E_int / (ζ(N) k_B)`.
For N ≥ 3 a cluster is liquid above 20 K below size 13, above 35 K
at 13 and above `35 + 0.069 (N−13)` K through 100. Beyond the table the
threshold stays at 41.003 K. The dimer retains its separate equilibrium
law. Model 1 and tabulated binding use Eq. 8 for the dimer. The default
drop Model 2 retains the bound oscillator law.

For g ≥ 3 the solver evaluates `K_C,g = (p0/k_B) T^(w−1) exp(−e_g/(k_B T))`.
The solid and liquid values of `(ln p0, w, e_bulk in J)` are
`(18.16779, 0.94225, 12.79e-21)` and `(19.985021, 0.11884, 10.83e-21)`.
The liquid barriers use Table II and a smooth A3 tail without magic peaks.
With `drop`, the liquid barrier is 0.85 times the solid one. Phase affects
the kinetic barrier for dissociation and RRK loss. The binding ledger is
common to both phases, so a phase change cannot inject energy. RRK loss
requires sufficient energy to pay the full binding difference.

`zhong_table` looks up the incoming cluster size in Table IV and holds
the probability at 0.90 above size 15. For N ≥ 2 the collision radius is
`r0 cbrt(N) + r_offset`. Monomers retain their own VHS diameter.

## Numerical conventions

* The pair rate uses VHS for two monomers and geometric hard spheres
  otherwise. The 36 NTC budgets use the larger statistical weight of each
  bin pair. A step freezes membership, rejects deleted entries and admits
  new products to the next step. Clusters advance their RRK clocks before
  selected encounters and again for the remaining step time.
* In the original single-species path, dissociation competes before
  sticking. The `diss_gamma` energy-dependent shape is
  normalized against the collision-weighted bound oscillator distribution
  to give `kr/Keq`. The GPU interpolates this factor on a log-temperature
  table. If the reactive rate exceeds the geometric rate, the excess
  contributes only dissociations. Disabling dissociation, evaporation
  and nucleation permits the continuous LB equipartition test.
* A configured thermostat rescales monomer peculiar velocities about their
  global mean. Uniform body acceleration, immersed walls, migration and
  load balancing are supported. The parser rejects combinations with
  octree AMR, unresolved point particles or mode-sum forcing.

### Collision scheduling on the GPU

Each step builds compact lists from the sorted particle ranges. Cells with
at least 1,536 simulators (512 for extended kinetics) receive
`K = floor(n / 128)` slices. Each occupied bin in a split cell gets a fresh
Fisher–Yates permutation. Slice `r` owns positions `r + K*j`, including the monomers
that can act as its third bodies. The shuffle runs disjoint swaps in
parallel and replays deferred swaps with the original random choices.

* The physical cell supplies one majorant and one rounded NTC budget per
  bin pair. For dense bins slice `r` processes proposals `r + K*j` on the original
  timestep. Repeated NTC proposals are allowed. A warp-sized block commits
  disjoint monomer encounters and reserves exclusive access for formation.
* For mixed and cluster pairs, independent lanes advance the particles in
  their own slices. Underpopulated pairs use the whole cell. Extended
  kinetics can repartition the monomer bath over a smaller number of
  clusters. Each lane follows the same sequence of random cluster indices
  and takes only the proposals owned by that lane, at their original times.
  This preserves the variation in proposals per cluster even when there is
  only one dimer per lane. Both paths retain the local spectator composition
  and exclude consumed reactants. The sampled spectator density in extended
  kinetics accounts for the fraction of the full bath assigned to the slice.
* Majorants reduce by maximum. Collision and reaction counts, weighted
  samples and population changes reduce by sum. Products have private
  chains and enter the next CSR at offsets from a prefix scan. All
  descriptors and partial results live in the startup `DeviceMemoryPool`.

The random streams of split cells differ from the unsplit reference.
For a controlled GPU comparison set `ClusterSimulationState::split_hot = false` before
calling `step`. The solver uses automatic splitting without a YAML option.

## Diagnostics

HDF5 cell densities and rates use m⁻³ and m⁻³ s⁻¹. Rates integrate all steps
in the output window. Other fields use `sample_every` and ratios of summed
moments. The following identities refer to the same sampling window.

| HDF5 fields | Population and meaning |
| --- | --- |
| `n_carrier` | Sum over carrier monomers. Present only for two or more gas species |
| `n_mon`, `n_atom`, `n_clu` | Free condensable monomers, all condensable atoms and condensable clusters, respectively |
| `g`, `N_ave` | `(n_atom − n_mon) / n_atom` and `(n_atom − n_mon) / n_clu`, zero for empty denominators |
| `R30` | `r0 cbrt(N_ave)` in m, excluding the collision radius offset |
| `number_density` | All entities, equal to `n_mon + n_clu + n_carrier` with absent carrier counts taken as zero |
| `velocity`, `temperature_tr` | Mass-weighted bulk velocity and translational temperature of all entities |
| `T_gas`, `T_clu` | Peculiar temperature of all monomers (falls back to the mixture temperature) and cluster internal temperature |
| `temperature_rot`, `temperature_vib` | Carrier mode energies divided by their sampled heat capacities |
| `energy_density` | Total kinetic and internal energy of every species less condensable binding energy, in J/m³ |

HDF5 root attributes and XDMF Information entries give the global running
`max_rpdim` and `n_rpdim_clip`. The extended path reports the maximum
formation rate divided by the NTC majorant and zero clipping. In the
original path saturation is counted after multiplying by
the tier boost and before capping probability at one. The Ar power law
can saturate at low relative energies even at unit weight. The example
keeps the first two weights at one and splits from N=4, so tiering adds
no boost to that probability. Compare against uniform weighting when
changing the table. The tiered scheme conserves in expectation.

## Optical output and observation stations

Optical fields and station histograms include only the condensable
species. Every cluster output includes `rayleigh_clu_m2`, the sampled sum of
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
over the size bin. Sum across sizes to get `n_mon + n_clu` for that annulus.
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

Run `./build/dsmc_tests '[stage2]'` for the carrier, Model 1, table and
jet tests. The comparison after a quench is a homogeneous kinetic test
of the trend in Fig. 12(b). The separate axisymmetric case measures the
effect of He at matched Ar partial pressure, inlet drift and temperature.

Run the known polydisperse mixture on two ranks with
`mpirun -n 2 --mca opal_cuda_support 1 ./build/dsmc_tests '[cluster-optics]' --order decl --rng-seed 1234`.

Run `./build/dsmc_tests '[hot-cell]'` for split-cell conservation and
`./build/dsmc_tests '[hot-stat]'` for a paired 32-seed comparison with the
unsplit implementation. The latter checks both relative error and the
standard error of the paired differences. The `[cluster-bench]` target
times the two uniform controls and a 64-cell reactive throat fixture at
4 bar and 150 K with 8,192 initial simulators per cell.
