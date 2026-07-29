"""Post-processing and validation for MPHAT two-stream instability runs.

Reads simulation output (field and particle CSV dumps) and produces three
validation figures:

  1. Phase space (x, v_x) at a chosen step
  2. Field energy growth with an exponential fit over the linear phase
  3. Per-mode Fourier amplitude growth

All physical parameters are read from the simulation's input.json so the
analysis cannot drift from the run it describes.

Usage:
    python postprocess.py --data run --config input.json --out figures
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------
# Physical constants (SI)
# --------------------------------------------------------------------------
ELEMENTARY_CHARGE = 1.602_176_634e-19  # C
ELECTRON_MASS = 9.109_383_56e-31  # kg
VACUUM_PERMITTIVITY = 8.854_187_812_8e-12  # F/m

# Maximum growth rate of the cold two-stream instability for two symmetric
# counter-streaming beams, in units of the total plasma frequency.
COLD_GROWTH_CEILING = 1.0 / (2.0 * np.sqrt(2.0))  # = 0.3536


# --------------------------------------------------------------------------
# Plot styling
# --------------------------------------------------------------------------
def set_plot_style() -> None:
    """Apply a consistent, presentation-quality matplotlib style."""
    plt.rcParams.update(
        {
            "figure.figsize": (8.0, 5.0),
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "axes.linewidth": 1.2,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.8,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "xtick.minor.size": 3,
            "ytick.minor.size": 3,
            "xtick.top": True,
            "ytick.right": True,
            "legend.fontsize": 13,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "0.8",
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
        }
    )


# --------------------------------------------------------------------------
# Configuration and file discovery
# --------------------------------------------------------------------------
class RunConfig:
    """Simulation parameters derived from the run's input.json."""

    def __init__(self, config_path: Path):
        with open(config_path) as handle:
            cfg = json.load(handle)

        self.dt: float = cfg["control"]["dt"]
        self.num_cells: int = cfg["geometry"]["num_cells"]
        self.length: float = cfg["geometry"]["length"]
        self.species: list = cfg["species"]
        self.n0: float = sum(s["density_m3"] for s in self.species)
        self.t0: float = max(s.get("temperature_K", 0.0) for s in self.species)

        output = cfg.get("output", {})
        self.field_prefix: str = output.get("file_prefix_fields", "fields")
        self.particle_prefix: str = output.get("file_prefix_particles", "particles")

        self.omega_pe: float = np.sqrt(
            self.n0 * ELEMENTARY_CHARGE**2 / (ELECTRON_MASS * VACUUM_PERMITTIVITY)
        )
        self.gamma_theory: float = COLD_GROWTH_CEILING * self.omega_pe

    def __str__(self) -> str:
        return (
            f"  n0        = {self.n0:.3e} m^-3\n"
            f"  T0        = {self.t0:.1f} K\n"
            f"  dt        = {self.dt:.3e} s\n"
            f"  cells     = {self.num_cells}\n"
            f"  omega_pe  = {self.omega_pe:.4e} rad/s\n"
            f"  gamma_max = {self.gamma_theory:.4e} rad/s "
            f"({COLD_GROWTH_CEILING:.4f} omega_pe)"
        )


def _step_number(path: Path) -> int:
    """Extract the trailing step index from a dump filename."""
    match = re.search(r"_(\d+)\.csv$", path.name)
    if match is None:
        raise ValueError(f"Cannot parse step number from {path.name}")
    return int(match.group(1))


def find_field_files(data_dir: Path, prefix: str) -> list[Path]:
    """Return field dump files sorted by simulation step."""
    files = sorted(data_dir.glob(f"{prefix}_*.csv"), key=_step_number)
    if not files:
        raise FileNotFoundError(
            f"No field dumps matching '{prefix}_*.csv' in {data_dir.resolve()}"
        )
    return files


# --------------------------------------------------------------------------
# Data reduction
# --------------------------------------------------------------------------
def field_energy(path: Path) -> float:
    """Electrostatic field energy, 0.5 * eps0 * sum(E^2) * dx, in joules."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    dx = data["x"][1] - data["x"][0]
    return 0.5 * VACUUM_PERMITTIVITY * np.sum(data["E"] ** 2) * dx


def mode_amplitudes(
    files: list[Path], num_cells: int, modes: tuple[int, ...]
) -> dict[int, np.ndarray]:
    """Fourier amplitude of the electric field for each requested mode.

    Only the physical cells are transformed; the solver's ghost padding is
    excluded so the transform window spans exactly one spatial period.
    """
    amplitudes: dict[int, list[float]] = {m: [] for m in modes}
    for path in files:
        data = np.genfromtxt(path, delimiter=",", names=True)
        e_field = np.asarray(data["E"])[:num_cells]
        spectrum = np.abs(np.fft.rfft(e_field))
        for mode in modes:
            amplitudes[mode].append(
                spectrum[mode] if mode < len(spectrum) else np.nan
            )
    return {m: np.asarray(values) for m, values in amplitudes.items()}


# --------------------------------------------------------------------------
# Growth-rate fitting
# --------------------------------------------------------------------------
def fit_exponential(
    time: np.ndarray, signal: np.ndarray, mask: np.ndarray, squared: bool
) -> tuple[float, float, float, float]:
    """Fit signal ~ exp(rate * t) over a masked window.

    If ``squared`` is True the signal is an energy-like quantity growing as
    exp(2*gamma*t), so the fitted slope is halved.

    Returns (gamma, r_squared, slope, intercept).
    """
    log_signal = np.log(signal[mask])
    slope, intercept = np.polyfit(time[mask], log_signal, 1)
    gamma = slope / 2.0 if squared else slope

    predicted = intercept + slope * time[mask]
    ss_res = np.sum((log_signal - predicted) ** 2)
    ss_tot = np.sum((log_signal - log_signal.mean()) ** 2)
    r_squared = 1.0 - ss_res / ss_tot

    return gamma, r_squared, slope, intercept


def report_fit(label: str, gamma: float, r_squared: float, cfg: RunConfig) -> None:
    """Print a fitted growth rate alongside its validation checks."""
    ratio = gamma / cfg.gamma_theory
    r2_verdict = "ok" if r_squared > 0.98 else "low - check window"
    ceiling_verdict = "ok" if ratio < 1.05 else "UNPHYSICAL - fit is wrong"

    print(f"\n{label}")
    print(f"  gamma   = {gamma:.4e} rad/s = {gamma / cfg.omega_pe:.3f} omega_pe")
    print(f"  theory  = {cfg.gamma_theory:.4e} rad/s = {COLD_GROWTH_CEILING:.3f} omega_pe")
    print(f"  R^2     = {r_squared:.4f}  ({r2_verdict})")
    print(f"  ceiling = {ratio:.2f}x     ({ceiling_verdict})")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_phase_space(path: Path, step: int, out_path: Path) -> None:
    """Scatter plot of particle phase space (x, v_x)."""
    data = np.genfromtxt(path, delimiter=",", names=True)

    fig, ax = plt.subplots()
    ax.scatter(
        data["pos_0"] * 1e3,
        data["vel_0"] / 1e6,
        s=1.0,
        alpha=0.25,
        color="#1f4e79",
        edgecolors="none",
        rasterized=True,
    )
    ax.set_xlabel("Position (mm)")
    ax.set_ylabel(r"Velocity $v_x$ ($10^6$ m/s)")
    ax.set_title(f"Electron phase space, step {step}")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_energy_growth(
    time: np.ndarray,
    energy: np.ndarray,
    mask: np.ndarray,
    slope: float,
    intercept: float,
    gamma: float,
    cfg: RunConfig,
    out_path: Path,
) -> None:
    """Field energy on a log axis with the fitted linear-phase envelope."""
    fig, ax = plt.subplots()
    ax.semilogy(time * 1e9, energy, "o-", color="#1f4e79", label="Field energy")
    ax.semilogy(
        time[mask] * 1e9,
        np.exp(intercept + slope * time[mask]),
        "--",
        color="#c0392b",
        label=rf"Fit: $\gamma$ = {gamma / cfg.omega_pe:.3f} $\omega_{{pe}}$",
    )
    ax.axvspan(
        time[mask].min() * 1e9,
        time[mask].max() * 1e9,
        color="#c0392b",
        alpha=0.08,
        label="Fit window",
    )
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Field energy (J)")
    ax.set_title("Two-stream instability: field energy growth")
    ax.legend(loc="lower right")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_mode_growth(
    time: np.ndarray,
    amplitudes: dict[int, np.ndarray],
    mask: np.ndarray,
    slope: float,
    intercept: float,
    gamma: float,
    cfg: RunConfig,
    out_path: Path,
) -> None:
    """Per-mode Fourier amplitude with the mode-1 linear-phase fit overlaid."""
    colors = ["#1f4e79", "#e67e22", "#27ae60", "#c0392b", "#8e44ad"]

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    for index, (mode, amps) in enumerate(sorted(amplitudes.items())):
        ax.semilogy(
            time * 1e9,
            amps,
            "o-",
            ms=3.5,
            lw=1.6,
            color=colors[index % len(colors)],
            label=f"Mode {mode}",
        )
    ax.semilogy(
        time[mask] * 1e9,
        np.exp(intercept + slope * time[mask]),
        "--",
        color="black",
        lw=2.4,
        label=rf"Mode 1 fit: {gamma / cfg.omega_pe:.3f} $\omega_{{pe}}$",
    )
    ax.axvspan(
        time[mask].min() * 1e9, time[mask].max() * 1e9, color="0.6", alpha=0.15
    )
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(r"$|E_k|$ Fourier amplitude")
    ax.set_title("Two-stream instability: per-mode amplitude growth")
    ax.legend(loc="lower right", ncol=2)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  wrote {out_path}")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze MPHAT two-stream output and produce validation figures."
    )
    parser.add_argument(
        "--data", type=Path, default=Path("run"), help="Directory holding CSV dumps"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("input.json"), help="Simulation input file"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("figures"), help="Directory for output figures"
    )
    parser.add_argument(
        "--fit-start", type=float, default=1.40, help="Fit window start (ns)"
    )
    parser.add_argument(
        "--fit-end", type=float, default=2.5, help="Fit window end (ns)"
    )
    parser.add_argument(
        "--phase-step",
        type=int,
        default=None,
        help="Step to plot phase space for (default: latest available)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_plot_style()

    cfg = RunConfig(args.config)
    print("Run parameters:")
    print(cfg)

    args.out.mkdir(parents=True, exist_ok=True)

    # --- field energy time series -----------------------------------------
    field_files = find_field_files(args.data, cfg.field_prefix)
    steps = np.array([_step_number(f) for f in field_files])
    time = steps * cfg.dt
    energy = np.array([field_energy(f) for f in field_files])
    print(f"\nLoaded {len(field_files)} field dumps "
          f"(steps {steps.min()}-{steps.max()})")

    mask = (time > args.fit_start * 1e-9) & (time < args.fit_end * 1e-9)
    if mask.sum() < 5:
        raise SystemExit(
            f"Only {mask.sum()} points in the fit window "
            f"[{args.fit_start}, {args.fit_end}] ns. Widen the window or "
            f"reduce the dump interval and re-run."
        )

    gamma_e, r2_e, slope_e, intercept_e = fit_exponential(
        time, energy, mask, squared=True
    )
    report_fit("Field-energy fit (all modes)", gamma_e, r2_e, cfg)

    # --- per-mode spectral amplitudes -------------------------------------
    amplitudes = mode_amplitudes(field_files, cfg.num_cells, modes=(1, 2, 3, 4))
    gamma_m, r2_m, slope_m, intercept_m = fit_exponential(
        time, amplitudes[1], mask, squared=False
    )
    report_fit("Mode-1 amplitude fit (linear phase)", gamma_m, r2_m, cfg)

    # --- figures ----------------------------------------------------------
    print("\nFigures:")
    plot_energy_growth(
        time, energy, mask, slope_e, intercept_e, gamma_e, cfg,
        args.out / "energy_growth.png",
    )
    plot_mode_growth(
        time, amplitudes, mask, slope_m, intercept_m, gamma_m, cfg,
        args.out / "mode_growth.png",
    )

    particle_files = sorted(
        args.data.glob(f"{cfg.particle_prefix}_*.csv"), key=_step_number
    )
    if particle_files:
        target = (
            particle_files[-1]
            if args.phase_step is None
            else next(
                (f for f in particle_files if _step_number(f) == args.phase_step),
                particle_files[-1],
            )
        )
        plot_phase_space(target, _step_number(target), args.out / "phase_space.png")
    else:
        print("  no particle dumps found; skipping phase-space figure")


if __name__ == "__main__":
    main()