# Post-processing

Analysis and validation tooling for TwoStream output. Reads the CSV dumps from a
simulation run and produces three figures plus a printed growth-rate
validation report.

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.9+ (uses `list[Path]`-style annotations).

## Quick start

From the repository root, after a simulation run:

```bash
python postprocess.py --data run --config input.json --out figures
```

This reads every field dump in `run/`, fits the instability growth rate, and
writes `energy_growth.png`, `mode_growth.png`, and `phase_space.png` into
`figures/`.

## Arguments

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `run` | Directory containing the CSV dumps |
| `--config` | `input.json` | Simulation input file the run used |
| `--out` | `figures` | Directory for output figures (created if absent) |
| `--fit-start` | `1.20` | Start of the growth-rate fit window, in ns |
| `--fit-end` | `1.76` | End of the growth-rate fit window, in ns |
| `--phase-step` | latest | Step number to plot phase space for |

All physical parameters — timestep, cell count, reference density — are read
from `--config`, so the analysis always matches the run that produced the
data. Nothing is hardcoded.

## Output

The script prints the run parameters, then a fit report for two independent
measurements of the growth rate:

```
Field-energy fit (all modes)
  gamma   = 1.9848e+09 rad/s = 0.352 omega_pe
  theory  = 1.9946e+09 rad/s = 0.354 omega_pe
  R^2     = 0.9948  (ok)
  ceiling = 1.00x     (ok)
```

- **Field-energy fit** sums all modes. Energy grows as `exp(2*gamma*t)`, so the
  fitted slope is halved.
- **Mode-1 amplitude fit** isolates the seeded mode via a spatial FFT.
  Amplitude grows as `exp(gamma*t)`, so the slope *is* gamma. This is usually
  the cleaner measurement, because the total energy is a sum of exponentials
  once harmonics appear and therefore curves in log space.

### The two guardrails

Both are printed with a verdict, and both must pass before a number is
trustworthy:

- **`R^2`** — is the fit window actually a straight line? Below ~0.98 means the
  window includes curvature: either the noise-emergence transient at the start
  or the saturation rollover at the end.
- **`ceiling`** — is the rate physically possible? The cold two-stream
  instability cannot grow faster than `omega_pe / (2*sqrt(2))` = 0.354
  `omega_pe`. Anything above ~1.0x means the fit captured something other than
  linear growth, no matter how good `R^2` looks.

A high `R^2` with an over-ceiling rate is the most misleading failure: it means
a short transient was fit cleanly. Trust neither number alone.

## Choosing the fit window

The defaults suit the validated two-stream configuration. For any other run,
set the window by looking at the figures rather than guessing:

1. Run once with the defaults.
2. Open `mode_growth.png`. The shaded band shows the current window and the
   dashed line shows the fit.
3. If the dashed line does not hug the straight portion of the mode-1 curve,
   adjust `--fit-start` / `--fit-end` and re-run. This is fast — it only
   re-reads CSVs, no simulation required.

The linear phase is the straight segment on the log axis, *after* the mode
emerges from the initial noise floor and *before* it saturates at its first
peak. Aim for at least ten points and roughly one decade of growth.

If the window contains fewer than five points the script exits with a message
rather than fitting: reduce `dump_fields.interval` in the input file and re-run
the simulation for denser sampling.

## Figures

| File | Content |
|---|---|
| `energy_growth.png` | Total field energy vs. time, log axis, fit and window overlaid |
| `mode_growth.png` | Fourier amplitude of modes 1–4, with the mode-1 fit |
| `phase_space.png` | Particle phase space `(x, v_x)` at the selected step |

Only the physical cells are transformed in the FFT; the solver's ghost padding
is excluded so the transform window spans exactly one spatial period.

## Troubleshooting

**`No field dumps matching ...`** — check that `--data` points at the directory
holding the CSVs, and that `dump_fields.enabled` was `true` for the run.

**`Only N points in the fit window`** — the window is too narrow, or the dump
interval is too coarse. Widen the window, or reduce `dump_fields.interval` and
re-run.

**Phase-space plot fails on column names** — the script expects the `pos_0`,
`vel_0` headers written by `Output.hpp`. If the dump format changed, update the
field names in `plot_phase_space`.

**`R^2` will not exceed ~0.95 for any window** — the growth may not be a single
clean exponential. Check `mode_growth.png` for two or more modes rising
together; competing modes sum to a curve rather than a line, and the mode-1
amplitude fit should be used instead of the total-energy fit.