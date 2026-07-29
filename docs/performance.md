# Performance

Measurements from the development machine. These are single-machine numbers on
consumer hardware, not a benchmark — treat them as indicative of where time is
spent rather than as absolute performance figures.

A narrative account of how these results were arrived at, including the
debugging that preceded them, is in [user_log.md](user_log.md).

---

## Test setup

| | |
|---|---|
| Platform | WSL2 on Windows, 8 logical cores |
| Compiler | GCC 13.3, `-DCMAKE_BUILD_TYPE=Release` |
| Backend | Kokkos 5.1.1, **OpenMP only** (see below) |
| Case | Two-stream: 100,000 macroparticles, 412 cells, 2300 steps |
| Affinity | `OMP_PROC_BIND=spread OMP_PLACES=threads` |

Timings are wall clock from the built-in run summary, taken with file output
disabled so CSV writes do not contaminate the numbers.

**Only the OpenMP backend was benchmarked.** The Serial backend runs correctly
but was not systematically timed. The CUDA backend could not be run on this
machine — see [GPU backend](#gpu-backend) below.

---

## Field solver comparison

The dominant performance factor is the choice of field solver.

| Threads | Jacobi (2000 sweeps) | Direct | Speedup |
|---:|---:|---:|---:|
| 1 | 17.96 s | 10.57 s | 1.7× |
| 2 | 16.36 s | 7.90 s | 2.1× |
| 4 | — | 5.97 s | — |
| 8 | 20.74 s | 4.40 s | 4.7× |

## Strong scaling

| Threads | Direct solver | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 10.57 s | 1.00× | 100% |
| 2 | 7.90 s | 1.34× | 67% |
| 4 | 5.97 s | 1.77× | 44% |
| 8 | 4.40 s | 2.40× | 30% |

With the Jacobi solver the same case did not scale at all — eight threads ran
**slower** than one (0.87×). Each Jacobi sweep ends in a synchronising
reduction for the convergence check, so a 412-cell grid produced millions of
very small kernel launches per run and synchronisation overhead dominated the
parallel work. Adding threads added synchronisation cost without adding useful
parallel work.

The direct solver removes the iteration entirely: on a periodic domain the
three-point Laplacian is equivalent to Gauss's law plus the definition of the
potential, so two prefix sums give the exact solution in O(N). Scaling becomes
positive, and the result is exact to machine precision rather than leaving a
residual roughly thirty times the requested tolerance.

Roughly 33% of runtime still does not scale at eight threads. Likely
contributors, not yet separated: the two reductions inside the direct solve,
atomic contention in charge deposition onto a small grid, limited parallelism
in the scan at this problem size, and memory bandwidth.

---

## Notes on measurement

**Build type matters more than anything else measured here.** An early build
configured without `CMAKE_BUILD_TYPE` ran roughly an order of magnitude slower
than the same code with `Release`. Any timing taken without optimisation
enabled is meaningless.

**Diagnostics and file output are not free.** The per-interval energy and CFL
diagnostics each launch reductions, and CSV writes are synchronous. Timing runs
here were taken with dumps disabled and a large diagnostic interval.

---

## GPU backend

The CUDA build compiles and links, and the resulting binary contains correct
native `sm_75` cubins for the target card. It nevertheless segfaults during
Kokkos initialisation, before any simulation work begins.

The fault was traced with `gdb` to the NVIDIA driver's PTX just-in-time
compiler, invoked from `cudaGetDeviceCount()`:

```
#0  libnvidia-ptxjitcompiler.so.1
#1  __cuda_CallJitEntryPoint ()      libnvidia-ptxjitcompiler.so.1
...
#10 cudaGetDeviceCount ()            libcudart.so.13
#11 Kokkos::Impl::get_visible_devices ()
#12 Kokkos::Cuda::impl_initialize ()
#13 Kokkos::initialize ()
#14 main ()
```

No MPHAT code appears in the trace. A minimal CUDA program making the same
`cudaGetDeviceCount()` call runs correctly on the same machine and reports the
device as `sm_75`, so CUDA itself is functional; the difference is the presence
of device code in the binary that the driver processes at load time.
Suppressing PTX emission was attempted but the relevant CMake variable does not
reach `nvcc`, because Kokkos compiles device code through its own launch
wrapper as a CXX language.

This appears to be a defect in the WSL NVIDIA driver's JIT path rather than
anything in MPHAT. GPU performance is therefore uncharacterised.

The port work stands regardless. Making the kernels CUDA-compatible required
changes that a host-only build never exercises and that are correctness
improvements in their own right: class-capturing lambdas replaced with
value-captured locals, variables bound before `if constexpr` blocks, and
`std::` math functions replaced with device-callable `Kokkos::` equivalents.

---

## Reproducing

```bash
cmake -S . -B build-omp -DKokkos_ENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-omp -j

for n in 1 2 4 8; do
  OMP_PROC_BIND=spread OMP_PLACES=threads \
    ./build-omp/PIC_v0 examples/two_stream/input.json --kokkos-num-threads=$n
done
```

Set both `dump_fields.enabled` and `dump_particles.enabled` to `false` and
`diagnostic_interval` to a large value for clean timing runs in the input.json.