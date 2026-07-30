# MPHAT

**Multi-Physics Hybrid Accelerated Toolkit** — a 1D electrostatic particle-in-cell (PIC) plasma simulation written in C++20 on [Kokkos](https://github.com/kokkos/kokkos).

The solver has been validated against linear two-stream instability theory, reproducing the analytic growth rate to within ~1%.

---

## What it does

Each timestep runs the standard explicit PIC cycle:

1. **Scatter** — deposit macroparticle charge to the grid using cloud-in-cell weighting.
2. **Solve** — compute the electrostatic potential from the charge density, then `E = -∇φ`.
3. **Gather and push** — interpolate `E` to particle positions and advance them with a leapfrog integrator.
4. **Boundaries** — apply periodic, reflecting, or vacuum conditions.

### Current capabilities

| | |
|---|---|
| Dimensionality | 1D (1D3V: one spatial dimension, three velocity components) |
| Physics | Electrostatic, collisionless |
| Field solvers | Direct (exact, O(N), periodic) or Jacobi (iterative, any boundary) |
| Boundaries | Periodic, reflecting, vacuum |
| Species | Arbitrary number, each with its own density, temperature, drift, mass, and charge |
| Units | SI throughout |
| Parallelism | Kokkos — Serial and OpenMP backends tested |
| Configuration | JSON input with a published schema |
| Output | CSV field and particle dumps, independently controlled |

### Design notes

- **Struct-of-Arrays particle layout**, for coalesced memory access.
- **Compile-time dimensionality** via `template <int Dim>` and `if constexpr`, so the dimensional branch costs nothing at runtime.
- **SI units throughout.** State is stored in physical units; dimensionless groups (`ω_pe·dt`, `v·dt/dx`, `dx/λ_D`) are formed only where a numerical stability question is being asked. No single physics' natural scale is privileged, which matters for the planned DSMC coupling where collision scales differ from plasma scales by orders of magnitude.
- **Plasma parameters are derived from the species list.** `ω_pe` and `λ_D` are summed over every species (`ω_p² = Σ n_s q_s²/ε₀m_s`), so there is one source of truth for the plasma state and the formulas already generalise to ions.
- **Startup stability checks** report the plasma parameters and warn if the timestep or grid resolution violates the standard PIC requirements before a run begins.
- **Direct field solve.** On a periodic domain the three-point Laplacian is algebraically equivalent to Gauss's law plus the definition of the potential, so two prefix sums (`Kokkos::parallel_scan`) solve the system exactly in O(N) with no iteration.
- **Macroparticle weighting** is applied once at definition: charge and mass both carry the weight, so the charge-to-mass ratio used in the push is weight-independent by construction.
- **Device-portable kernels.** Parallel regions capture by value, use `Kokkos::` math functions rather than `std::`, and avoid first-capturing variables inside `if constexpr` — restrictions imposed by CUDA extended lambdas.

---

## Build

**Requirements:** CMake ≥ 3.16 and a C++20 compiler.

Kokkos (5.1.1) and nlohmann/json (3.11.3) are fetched and built automatically — no manual dependency installation. The first configure downloads and compiles Kokkos, which takes several minutes and needs network access.

```bash
git clone https://github.com/rMcDonald17/MPHAT.git
cd MPHAT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Configure with `-DCMAKE_BUILD_TYPE=Release`. An unoptimised build is roughly an order of magnitude slower.

### Backends

Select the Kokkos execution space at configure time, one build directory per backend:

```bash
# Multithreaded CPU
cmake -S . -B build-omp -DKokkos_ENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=Release

# NVIDIA GPU (arch flag must match the card; TURING75 = compute 7.5)
cmake -S . -B build-cuda -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_TURING75=ON \
      -DCMAKE_BUILD_TYPE=Release
```

For OpenMP, set thread affinity as Kokkos recommends:

```bash
OMP_PROC_BIND=spread OMP_PLACES=threads \
  ./build-omp/PIC_v0 examples/two_stream/input.json --kokkos-num-threads=8
```

Serial and OpenMP are tested. The CUDA build compiles and produces correct native cubins but does not currently run on the development machine — see [docs/performance.md](docs/performance.md).

### Options

| Option | Default | Effect |
|---|---|---|
| `ENABLE_DIAGNOSTICS` | `ON` | Per-interval energy, particle-count, and CFL diagnostics to console. Adds reductions; disable for timing runs. |
| `BUILD_TESTS` | `OFF` | Build the unit tests. |

---

## Run

```bash
./build/PIC_v0 examples/two_stream/input.json
```

Every simulation parameter lives in the JSON input file. `input.schema.json` documents each field and enables editor validation and autocompletion; configs reference it by relative path:

```json
{ "$schema": "../../input.schema.json", ... }
```

On startup the run prints the derived plasma parameters and any stability warnings; on completion it prints the backend, wall time, and throughput in particle-steps per second.

Output is written as CSV — field snapshots (`x, rho, phi, E`) and particle snapshots (`id, pos, vel`) — each with an independent enable flag, dump interval, and stride.

---

## Example: two-stream instability

[`examples/two_stream/`](examples/two_stream/) contains the validated test case: two counter-streaming electron beams seeded with a small density perturbation at the wavenumber of peak linear growth.

| | |
|---|---|
| Measured growth rate | 0.351 ω_pe |
| Analytic cold-beam maximum, ω_pe/(2√2) | 0.354 ω_pe |
| Agreement | ~1% |

The directory includes the input file, a post-processing script that produces the validation figures and fits the growth rate, and the resulting plots. Its README explains how to run the analysis and how to read the growth-rate report.

---

## Tests

```bash
cmake -S . -B build -DBUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Two suites, running in well under a second:

- **`test_poisson`** — solves for an analytic sinusoidal charge distribution and checks the result against the exact discrete solution to machine precision, against the continuum solution to discretisation order, verifies second-order convergence under grid refinement, and cross-checks the Jacobi and direct solvers against each other.
- **`test_scatter`** — checks that charge deposition conserves total charge, that uniform particle loading recovers the declared number density, and that cloud-in-cell weighting splits correctly for particles on a node and at a cell centre.

---

## Performance

Measured scaling and profiling results are in [docs/performance.md](docs/performance.md). A narrative account of the development and validation work is in [docs/user_log.md](docs/user_log.md).

---

## Repository layout

```
include/            Header-only kernels and data structures
src/                Entry point, parser, boundary implementations
tests/              Unit tests (CTest)
docs/               Performance results and development log
input.schema.json   JSON Schema for the input format
examples/
  two_stream/       Validated case: config, analysis script, figures
```

---

## Roadmap / future work

**Solvers and boundaries**
- Direct solve for bounded (Dirichlet/Neumann) domains; currently these fall back to Jacobi
- Field solver behind a common interface, enabling Krylov and multigrid methods (Kokkos Kernels, Trilinos) for unstructured and higher-dimensional geometries

**Dimensionality**
- 2D and 3D electrostatic support — the templated structure is in place, but the kernels are 1D-only
- Electromagnetic field solve

**Physics**
- DSMC collision operator and PIC–DSMC coupling, targeting hypersonic reentry plasmas
- Ion species and multi-temperature plasmas (the plasma-parameter formulas already generalise)

**Performance**
- Investigate the remaining non-scaling fraction under OpenMP
- Resolve the CUDA runtime issue and characterise GPU performance
- Particle sorting or privatised deposition to reduce atomic contention

**Testing and tooling**
- Boundary condition tests, including multi-domain periodic wraparound
- Energy conservation as an automated regression check
- Continuous integration

---

## License

MIT — see [LICENSE](LICENSE).