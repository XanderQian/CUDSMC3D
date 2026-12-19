<p align="center">
  <img src="assets/logo.png" alt="CUDSMC3D Logo" width="680">
</p>

<h3 align="center">GPU-Accelerated Multi-GPU 3-D & 2-D Axisymmetric DSMC Solver</h3>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-23%20(host)%20%2F%20CUDA%2020-00599C?logo=cplusplus" alt="C++23 / CUDA 20">
  <img src="https://img.shields.io/badge/CUDA-12.2%2B%20(sm__70%20%7C%20sm__75%20%7C%20sm__80)-76B900?logo=nvidia" alt="CUDA">
  <img src="https://img.shields.io/badge/MPI%20%2B%20NCCL-Multi--GPU-0E7490" alt="MPI + NCCL">
  <img src="https://img.shields.io/badge/HDF5%20%2B%20XDMF-Parallel%20I%2FO-1E293B" alt="Parallel HDF5">
</p>

---

**CUDSMC3D** is a modern, high-throughput **Direct Simulation Monte Carlo (DSMC)** solver engineered from the ground up for NVIDIA GPUs and multi-GPU clusters. Written in **C++23 (host)** and **CUDA C++20 (device)**, it uses a single-GPU-per-rank sorted-particle architecture with arena-allocated device memory (zero runtime `cudaMalloc` in the solver hot path), hybrid **NCCL intra-node / CUDA-aware MPI inter-node** particle migration, and parallel **HDF5 + XDMF** output.

## Key Features

- **Core Gas Kinetics**: VHS/VSS collision models, serial Larsen–Borgnakke rotational/vibrational energy exchange, multi-species mixtures, and lazy PCG32 RNG seeded per use-site.
- **GPU-Native Octree / Quadtree AMR**: Two-level root Cartesian block + flat arena tree pool (`amr:`), supporting both 2-D quadtree (`K=4`) and 3-D octree (`K=8`) adaptation completely on the GPU.
- **Dynamic Multi-GPU Load Balancing**: Automated slab/block rebalancing (`balance:`) with hybrid NCCL GPU-direct and CUDA-aware MPI exchange.
- **Immersed Bodies & Internal Conduction**: Analytic quadrics (`sphere`, `ellipsoid`, `circle`, `ellipse`) with prescribed/two-way free rigid motion and contacts, watertight STL meshes (exact triangle hits + SDF), cut-cell flow fractions, and body-fitted Gmsh P1 FEM thermal conduction (`cond_mesh:`).
- **Two-Phase Coupling (`pp:`)**: Unresolved point-particle coupling (Singh drag, GSS heat transfer, LSD soft-sphere DEM, device-resident fast path) and resolved finite-size moving grains (`surfaces:`).
- **Driven Turbulence**: Physical-space constant-energetics mode-sum forcing (`forcing:`) with tripping windows/streaks and global peculiar-velocity thermostats (`thermostat: rescale | berendsen`).
- **Microscopic Cluster Nucleation (`cluster:`)**: Pure kinetic condensation/evaporation (no CNT), 8-bin logarithmic NTC, conservative tiered weighting with hysteresis, `cutoff`/`regularized`/`tce` nucleation kernels, multi-species non-condensable carrier gas (e.g., `Ar + He`), Bykov (2024) Model 1 & magic-number binding tables, phase states, and exact optical diagnostics (`rayleigh_m2`, `/csd` stations, forward Abel projection). See [src/condensation/README.md](src/condensation/README.md).
- **2-D Axisymmetric DSMC (`axisymmetric:`)**: Bird meridian-plane rotation, exact annular volumes & area-uniform radial sampling, optional radial cell weighting (`radial_weight:`), compact stagnation reservoirs (`reservoir:`), and arbitrary `[x_start, x_end]` solid plates/conical nozzles (`nozzle:`). See [src/axisymmetry/README.md](src/axisymmetry/README.md).

---

## Showcase Results (`analysis/`)

All results below are produced directly by `CUDSMC3D` and archived under [`analysis/`](analysis/).

### 1. Two-Way Coupled Grain–Shock Interaction & Resolved Finite-Size Grains

<table>
  <tr>
    <td align="center" width="55%">
      <img src="analysis/dust10k_fb_scan.png" alt="Two-way coupled 10k grain cloud feedback scan" width="100%"><br>
      <sub><b>10,000-grain shock feedback scan (2048 × 512)</b> — Mach field with two-way coupled point-particle cloud at <code>fnum_s = 1, 10, 50</code> (steps 15,000 &amp; 30,000). Strong collective back-reaction induces a bow shock and wake inside the grain cloud.</sub>
    </td>
    <td align="center" width="45%">
      <img src="analysis/dust10k_xl_summary.png" alt="10k grain cloud evacuation and conservation summary" width="100%"><br>
      <sub><b>Cloud evacuation &amp; momentum/energy history</b> — All 10,000 grains accelerate to ~260 m/s (~25% gas speed) and exit by <i>t</i> ≈ 1.0 ms with smooth gas momentum/energy coupling.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="analysis/grain2048_050000_equal.png" alt="64 resolved finite-size grains in Mach 3 channel" width="90%"><br>
  <sub><b>64 resolved finite-size grains (2048 × 512, Ma = 3.0, Kn<sub>D</sub> = 0.05, ppc = 100)</b> — Number density, local Mach number, and flow speed at step 50,000 (<i>t</i> = 0.500 ms).</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="analysis/grain2048.gif" alt="Resolved finite-size grain cloud animation" width="100%"><br>
      <sub>Resolved 64-grain Mach 3.0 channel interaction (<code>analysis/grain2048.gif</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="analysis/shockdust.gif" alt="Shock dust point-particle animation" width="100%"><br>
      <sub>Unresolved two-way coupled shock-dust cloud (<code>analysis/shockdust.gif</code>)</sub>
    </td>
  </tr>
</table>

---

### 2. GPU-Native Quadtree / Octree AMR & Multi-GPU Load Balancing

<table>
  <tr>
    <td align="center" width="50%">
      <img src="analysis/cyl_amr_64x64_ma5_004000.png" alt="2D quadtree AMR cylinder cross-flow" width="100%"><br>
      <sub><b>2-D Quadtree AMR cylinder cross-flow (Ma = 5.0, Kn<sub>D</sub> = 0.01)</b> — Root 64 × 64 refined to <code>max_level = 4</code> (27,574 leaves vs. 1,048,576 uniform 1024² cells, Δ<i>x</i><sub>4</sub> = 50 µm).</sub>
    </td>
    <td align="center" width="50%">
      <img src="analysis/ellipsoid_amr_64_fields.png" alt="3D octree AMR ellipsoid flow" width="100%"><br>
      <sub><b>3-D Octree AMR ellipsoid (Ma = 5.0, 4 MPI ranks)</b> — Root 64³, <code>max_level = 3</code>; orthogonal <i>xy</i> / <i>xz</i> density slices, Mach slice, and octree refinement level map at step 12,000.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="analysis/ellipse_amr_bal4_rankmap.png" alt="4-rank MPI quadtree AMR ownership map" width="100%"><br>
      <sub><b>4-rank MPI leaf ownership map</b> — Balanced quadtree-AMR partition across 4 GPUs (3,758 / 3,731 / 3,447 / 3,426 leaves; total 14,362).</sub>
    </td>
    <td align="center" width="50%">
      <img src="analysis/gpu_power_balance.png" alt="4x Tesla V100 GPU power and load balance timeline" width="100%"><br>
      <sub><b>4× Tesla V100 utilization &amp; balance (200k steps)</b> — Per-GPU power, SM/memory utilization, and imbalance factor <i>I</i> held steadily at 1.00 after initial repartitioning.</sub>
    </td>
  </tr>
</table>

---

### 3. Forced Homogeneous Isotropic Turbulence, Channel Flow & Taylor–Green Vortex

<table>
  <tr>
    <td align="center" width="50%">
      <img src="analysis/hit128c_spectrum.png" alt="Forced HIT 128^3 energy spectrum" width="100%"><br>
      <sub><b>Forced HIT energy spectrum (128³, ppc = 50, Kn = 0.004)</b> — Captures both the inertial <i>k</i><sup>−5/3</sup> cascade and the kinetic thermal-fluctuation <i>k</i><sup>2</sup> tail.</sub>
    </td>
    <td align="center" width="50%">
      <img src="analysis/channel_trip200_240000.png" alt="Compressible rarefied channel flow profiles" width="100%"><br>
      <sub><b>Rarefied channel flow (Re<sub>τ</sub> = 303, step 240,000)</b> — Mid-plane Mach slices, mean velocity profile vs. laminar parabola (<i>U<sub>b</sub></i> = 696 m/s), and density/temperature profiles.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="analysis/hit128c.gif" alt="Forced HIT 128^3 animation" width="100%"><br>
      <sub>Forced 128³ HIT slice evolution (<code>analysis/hit128c.gif</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="analysis/tgv_vort.gif" alt="3D Taylor-Green vortex animation" width="100%"><br>
      <sub>3-D Taylor–Green vortex vorticity evolution (<code>analysis/tgv_vort.gif</code>)</sub>
    </td>
  </tr>
</table>

---

## Dependencies

### Required Toolchain & Libraries

| Dependency | Version / Notes | Purpose |
| :--- | :--- | :--- |
| **CUDA Toolkit** | `12.2+` (tested with `12.2` & `12.8`) | Device compilation (`CUDA C++20`), `libcudart`, CUB primitives |
| **C / C++ Compiler** | GCC `12+` (tested with `12.3` & `14.4`) | Host compilation (`C++23`, `<format>` fallback provided for GCC 12) |
| **CMake** | `3.22+` (tested with `3.22` & `4.x`) | Build configuration (supports older CMake NVIDIA dialect tables) |
| **Ninja** or Make | Any recent version | Parallel build backend |
| **MPI** | OpenMPI `5.x` (CUDA-aware recommended) | Multi-rank domain decomposition & inter-node particle exchange |
| **HDF5 (Parallel)** | `1.14+` compiled with MPI support | Collective field/particle I/O (`HDF5_IS_PARALLEL` is strictly required) |
| **yaml-cpp** | `0.8+` | YAML simulation configuration parser |

### Optional Dependencies

| Dependency | Purpose |
| :--- | :--- |
| **NCCL** (`2.x`) | Intra-node GPU-direct particle exchange (auto-detected; falls back to MPI if absent) |
| **Catch2 v3** | Host, GPU, and MPI unit/verification test suites (`dsmc_tests`, `dsmc_mpi_tests`; auto-skipped if not found) |
| **Gmsh** | Generating body-fitted tetrahedral/triangular meshes for solid internal conduction (`cond_mesh:`) |
| **Python 3** (`numpy`, `h5py`, `matplotlib`, `scipy`, `pillow`) | Post-processing, plotting (`analysis/*.py`), and optical diagnostics (`tools/optical_diag.py`) |

### Recommended Conda Environment Setup

A conda-forge environment (`hpc`) provides the complete toolchain and parallel libraries:

```bash
conda create -n hpc -c conda-forge \
  cmake ninja compilers cuda-toolkit \
  openmpi nccl hdf5=*=mpi_openmpi* yaml-cpp catch2 \
  python numpy h5py matplotlib scipy pillow
conda activate hpc
```

*(If your repository uses a pre-configured `env.sh`, simply run `source env.sh`.)*

---

## Building

```bash
# Default local build (targets sm_70 + sm_75, e.g. V100 / RTX 2060 SUPER)
cmake -S . -B build -G Ninja
cmake --build build -j

# Targeting NVIDIA A100 (sm_80) or other GPU architectures
cmake -S . -B build_a100 -G Ninja -DCMAKE_CUDA_ARCHITECTURES="80"
cmake --build build_a100 --target dsmc -j

# Disable NCCL (MPI-only exchange)
cmake -S . -B build -G Ninja -DDSMC_WITH_NCCL=OFF
```

> **Note**: Host `.cpp` files compile as **C++23** while device `.cu` files compile as **CUDA C++20**. Shared headers remain C++20-clean for `nvcc`. On GCC 12 without `<format>`, [`src/io/TextFormatting.hpp`](src/io/TextFormatting.hpp) automatically supplies a header-only fallback.

---

## Verification & Running

```bash
# Unit & GPU verification suite (no MPI)
./build/dsmc_tests

# Full CTest suite (includes MPI exchange tests when Catch2 is installed)
cd build && ctest --output-on-failure

# Multi-GPU MPI test (CUDA-aware OpenMPI)
mpirun -n 2 --mca opal_cuda_support 1 ./build/dsmc_mpi_tests

# Smoke runs
./build/dsmc examples/couette3d.yaml
./build/dsmc examples/sphere3d.yaml
./build/dsmc examples/cluster_ar.yaml
./build/dsmc examples/axisym_freejet_ar.yaml
```

For multi-rank runs using OpenMPI + CUDA-aware transport, pass `--mca opal_cuda_support 1`.

---

## Repository Layout

```text
CUDSMC3D/
├── assets/          Project branding (logo.png)
├── analysis/        Post-processing scripts, benchmark logs, and showcase figures/GIFs
├── examples/        Ready-to-run YAML configs (AMR, multiphase, turbulence, cluster, axisym)
├── src/
│   ├── core/        POD types, concepts, VRAM arena, format_compat.hpp
│   ├── mesh/        Structured local block & GPU-native octree/quadtree AMR
│   ├── particle/    Particle AoS layout & flags
│   ├── gas/         Species table, VHS/VSS & Larsen–Borgnakke collision kernels
│   ├── bc/          Domain boundary conditions & face helpers
│   ├── surf/        Analytic quadrics, STL SDF/ray-tracing, Gmsh P1 FEM conduction
│   ├── pp/          Unresolved point-particle two-phase coupling & DEM
│   ├── fc/          Constant-energetics physical-space velocity forcing
│   ├── cluster/     Microscopic cluster kinetics, regularization, CSD & optical output
│   ├── axisymmetric/2-D axisymmetric geometry, radial weighting, reservoir & nozzle
│   ├── device/      CUDA kernels (kernels.cu, cluster.cu, axisymmetric.cu)
│   ├── parallel/    MPI env, NCCL communicator, route table, exchange, balance
│   └── io/          YAML config parser & parallel HDF5/XDMF writer
├── tests/           Catch2 host, GPU, cluster, axisymmetric, and MPI test suites
└── tools/           Optical diagnostics (Abel projection, CSD) & visualization utilities
```

## Visualization Convention

When generating new 2-D contour, slice, heatmap, or field figures, use ParaView's **`Rainbow Desaturated`** colormap uniformly as documented in [`AGENTS.md`](AGENTS.md#visualization--plotting-conventions).
