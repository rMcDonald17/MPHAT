# User Log

A working record of MPHAT's development: what was built, what broke, how it was
diagnosed, and why the design settled where it did. Kept separate from the
README and performance notes so those can stay short.

---

## Summary

MPHAT began as a 1D electrostatic PIC solver with a Jacobi field solve and a
normalised unit system. Over the course of validating it against two-stream
instability theory, several defects surfaced — in the unit system, the boundary
conditions, the macroparticle weighting, the density bookkeeping, and the field
solver's convergence. Each was found by comparing measurements against an
independently computed analytic result and refusing to accept any number that
violated a theoretical bound.

The code now uses SI units throughout, derives plasma parameters from the
species list, solves the periodic field exactly in O(N), and reproduces the
analytic two-stream growth rate to within ~1%.

---

## Validation methodology

The two-stream instability was chosen as the validation case because it has a
closed-form answer. For two symmetric counter-streaming cold beams, the maximum
growth rate over all wavenumbers is

    γ_max = ω_pe / (2√2) ≈ 0.354 ω_pe

occurring at `k·v_drift ≈ 0.61 ω_pe`. This gives both a target and, more
usefully, a **ceiling**: no measurement of the linear growth rate can exceed it.

That ceiling did the majority of the debugging work. Every time a fitted growth
rate came out above 0.354 ω_pe, something was wrong — and each time the fault
was real and identifiable. The measurement was never accepted by loosening the
comparison; the setup or the analysis was fixed until the number came out
physical.

Two guardrails are now enforced automatically by the post-processing script:
the fitted rate is reported as a ratio to the analytic ceiling, and the fit's
R² is reported alongside it. A high R² with an over-ceiling rate is the most
misleading failure mode — it means a short transient was fit cleanly — so
neither number is trusted alone.

---

## Defects found and fixed

### Charge normalisation inconsistent with ε₀

The original normalised unit system set `charge_scale = 1/e` while
independently setting `ε₀ = 1`. These two choices are not compatible: the
physical value of ε₀ is what relates charge to potential, so normalising charge
by `1/e` and then dividing by a unit permittivity inflated the field by roughly
ten orders of magnitude. Particles moved ~10¹⁰ cells per timestep.

The fix was to abandon normalisation and store state in SI. In a multiphysics
code there is no single natural scale — the plasma scales (Debye length,
plasma period) and the collision scales (mean free path, collision time) differ
by orders of magnitude and vary independently across a reentry flowfield. SI is
neutral between them; dimensionless groups are formed only where a specific
numerical question is being asked.

### Periodic boundary under-corrected

The periodic wrap applied a single domain-width shift:

```cpp
if (pos < min) pos += L;
else if (pos > max) pos -= L;
```

This assumes a particle overshoots by at most one domain width per step. With a
strong field, particles crossed several domain widths in a single push, the
single shift left them out of range, and the next charge deposition indexed
past the end of the array — a segfault that only appeared on the second
timestep.

Replaced with a floor-modulo reduction that handles arbitrary overshoot in one
operation and produces the half-open interval `[min, max)`:

```cpp
pos = pos - L * Kokkos::floor((pos - min) / L);
```

Separately, grid indices were computed with `static_cast<int>(x/dx)`, which
truncates toward zero and therefore maps negative positions to cell 0 with a
negative interpolation weight. Changed to `Kokkos::floor`.

### Macroparticle weight applied inconsistently

A macroparticle representing `W` real particles carries charge `W·q` and mass
`W·m`; the ratio `q/m` is unchanged. Initially the weight was applied only to
the charge used in deposition, so kinetic energy diagnostics were low by a
factor of `W` (~10¹⁰). Applying it at the point of use in the diagnostic fixed
the symptom but left the same trap for any future consumer of the mass array.

The weight is now applied **once, at definition**: `charges[s]` and `masses[s]`
both carry it, `q_over_m[s]` is computed from the bare values so the weight
cancels by construction. Deposition and diagnostics then read correct values
without needing to remember anything.

A subsequent bug came from the opposite direction — the deposition still
multiplied by the weight after it had been folded into `charges[]`, squaring it.
The general lesson: when a factor must appear exactly once, both failure modes
(zero times, twice) look like unrelated bugs, and the fix is to enumerate every
site that touches the factor rather than to adjust magnitudes.

### Reference density double-counted

The input file declared a single `reference_state.n0_ref_m3`, used both to
compute the macroparticle weight (**per species**) and to compute ω_pe and λ_D
(**for the whole plasma**). With two beams these readings disagree by a factor
of two in density, √2 in plasma frequency.

The consequence was subtle: the simulation was internally consistent, but every
comparison against theory used an ω_pe computed from half the actual density.
A measured growth rate reported as 0.466 ω_pe was in reality 0.330 ω_pe — the
apparent violation of the ceiling was a normalisation error in the analysis,
not a physics error.

The reference state was removed entirely. Each species now declares its own
`density_m3`, and plasma parameters are summed over the species list:

    ω_p² = Σ_s n_s q_s² / (ε₀ m_s)
    1/λ_D² = Σ_s n_s q_s² / (ε₀ k_B T_s)

There is now one source of truth for the plasma state, and the formulas already
generalise to ion species.

### Field solver never converged

Instrumenting the Jacobi loop to report its iteration count showed it exhausting
the 2000-sweep cap on **every** timestep, exiting with a residual around 3×10⁻⁵
against a requested tolerance of 10⁻⁶.

This is inherent to Jacobi rather than a tuning problem. Its convergence factor
on an N-cell grid is `cos(π/N)`, which for 412 cells is 0.99997 — reaching the
tolerance would require roughly 475,000 sweeps, and 2000 sweeps removes about
5.6% of the low-frequency error. The iteration count scales as O(N²).

The simulation nevertheless produced plausible results because φ is warm-started
from the previous timestep, so each solve tracks a small increment rather than
solving from scratch. But replacing the solver changed the measured growth rate,
confirming the under-convergence was affecting the physics.

The replacement exploits 1D structure. With `e[i]` the field at half-point
`(i+½)`, the three-point Laplacian is algebraically identical to

    e[i] - e[i-1]     =  ρ_i · dx / ε₀        (Gauss's law)
    φ(i+1) - φ(i)     = -e[i] · dx            (definition of potential)

so two prefix sums (`Kokkos::parallel_scan`) solve the system exactly, with the
integration constants fixed by periodicity. It is O(N), non-iterative, and
exact to machine precision. The loop closes consistently only because total
charge is zero — the solvability condition that was already being enforced for
the singular periodic operator turns out to be what makes the direct method
well-posed.

---

## Measurement pitfalls

Several apparently-clean growth-rate measurements turned out to be artifacts.
All were caught by the ceiling check.

**Seeded mode at the wrong wavenumber.** The first configuration placed mode 1
at `k·v_d = ω_pe`, which for two symmetric beams is the *marginal stability*
point where the cold growth rate is exactly zero — not the peak. Growth
observed there came from other modes. Retuning put mode 1 at `k·v_d = 0.61 ω_pe`.

**Fitting the noise-emergence transient.** Where the seeded mode first rises out
of the noise floor, the amplitude jumps steeply over a few points. A fit window
including this region returns a rate several times the physical maximum with
excellent R², because the segment genuinely is straight — it just is not
exponential growth.

**Fitting a nonlinear harmonic.** After the fundamental saturates it pumps
energy into its harmonics, which then rise steeply. An automated "dominant mode
by peak amplitude" selector picked mode 2 on this basis, even though linear
theory says mode 2 is stable at these parameters. The spectral plot makes the
distinction visible: the fundamental grows first, the harmonics rise later in
sequence.

**Seed amplitude too large.** With a 5% density perturbation the instability
reached saturation in barely one e-folding, leaving no clean exponential segment
to fit. Reducing the seed to 0.1% gave several e-foldings of linear growth and a
well-conditioned fit.

**Automated window selection.** A routine that maximised R² over candidate
windows repeatedly selected physically meaningless segments — a five-point
transient, a post-saturation oscillation flank. R² measures straightness, not
correctness. The window is now chosen by inspecting the plot, with the fit
overlaid so it can be checked visually, and both guardrails printed.

---

## CUDA port

The kernels were made GPU-portable, though the CUDA build cannot currently run
on the development machine (see [performance.md](performance.md) for the
driver-level root cause).

Three classes of change were required, none of which a host-only build
exercises:

- **`KOKKOS_CLASS_LAMBDA` captures `this`**, a host pointer that cannot be
  dereferenced on the device. Solver members are now copied to locals before
  each kernel. Note that where the local handles are swapped inside a loop, the
  members must be reassigned afterward or the field silently goes stale — a
  wrong-answer bug rather than a crash.
- **Extended lambdas cannot first-capture a variable inside `if constexpr`.**
  Variables are now bound at the top of the lambda body.
- **`std::` math functions are host-only.** Replaced with `Kokkos::floor`,
  `Kokkos::cos`, and similar.

---

## Testing

Two suites were added, each targeting a class of defect actually encountered.

`test_poisson` solves for an analytic sinusoidal charge distribution and checks
against the exact *discrete* solution to machine precision — which tests that
the solver inverts the operator it claims to — as well as against the continuum
solution to discretisation order, and confirms second-order convergence under
grid refinement. A missing 1/ε₀, an incorrect charge normalisation, or a missing
zero-mean projection all fail the first check immediately.

`test_scatter` verifies that deposition conserves total charge, that uniform
loading recovers the declared number density, and that cloud-in-cell weighting
splits correctly. The conservation check would have caught the double-weighting
bug in one assertion.

Both run in well under a second, which is the point: they can be run after every
edit rather than only when something looks wrong.

---

## Open questions

- What accounts for the ~33% non-scaling fraction under OpenMP? Candidates are
  the reductions in the direct solve, deposition atomics on a small grid,
  limited scan parallelism, and memory bandwidth — not yet separated.
- Does the CUDA JIT fault persist with a different driver branch, or a Kokkos
  build that emits no PTX?
- The Jacobi path remains for bounded problems, where it has the same O(N²)
  convergence issue. A direct or Krylov solver for Dirichlet/Neumann boundaries
  is needed before sheath problems can be run credibly.