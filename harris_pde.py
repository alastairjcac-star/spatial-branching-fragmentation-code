"""Solve the zero-loss Harris cascade equations on a log-threshold grid.

Run python harris_pde.py in the project environment to compare the direct
solution with counts.csv. The deterministic solver uses no simulated paths.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from plot_counts import load_counts


TYPES = ("electron", "photon")


def solve_threshold(theta, track_lengths, mu, gamma0, *, cells=4096, max_step=0.05):
    """Return mean counts indexed by observation, starting type and counted type.

    Both type axes use electron, photon order. The final cell centre is exactly
    x = -log(theta). Daughter arguments only involve smaller x, so the upper
    grid edge needs no artificial boundary condition.
    """
    times = np.asarray(track_lengths, dtype=float)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)):
        raise ValueError("Provide a sequence of finite observation lengths.")
    if times[0] < 0 or np.any(np.diff(times) < 0):
        raise ValueError("Observation lengths must be nonnegative and nondecreasing.")
    if not 0 < theta < 1 or not all(math.isfinite(r) and r >= 0 for r in (mu, gamma0)):
        raise ValueError("Use a threshold in (0, 1) and finite nonnegative rates.")
    if not isinstance(cells, int) or cells < 2 or not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("Use at least two cells and a finite positive maximum step.")

    dx = -math.log(theta) / (cells - 0.5)
    half_edges = (np.arange(cells) + 0.5) * dx
    # For a log-energy decrement y, the retained-electron kernel is
    # 1/(exp(y)-1). Gains and losses cancel on (0, dx/2) in the same cell.
    # Its integral beyond dx/2 supplies the complete diagonal loss, including
    # daughters outside the grid. Differences give exact off-diagonal weights.
    log_fractions = np.log(-np.expm1(-half_edges))
    retained = np.empty(cells)
    retained[0] = log_fractions[0]
    retained[1:] = np.diff(log_fractions)
    # A splitting photon samples the daughter kernel exp(-y) for each electron.
    pair = np.empty(cells)
    pair[0] = -np.expm1(-half_edges[0])
    pair[1:] = np.exp(-half_edges[:-1]) * -np.expm1(-dx)

    # Zero padding evaluates the one-sided grid sums by linear convolution.
    # The FFT only accelerates quadrature; track length is advanced by RK4.
    fft_length = 1 << (2 * cells - 2).bit_length()
    kernels = np.stack((mu * retained, 2 * gamma0 * pair))
    kernel_fft = np.fft.rfft(kernels, n=fft_length)[:, None, :]

    def derivative(state):
        electron, photon = state
        electron_fft = np.fft.rfft(electron, n=fft_length)
        result = np.fft.irfft(kernel_fft * electron_fft, n=fft_length)[..., :cells]
        # Emitted photons have a constant kernel in y. Each preceding cell
        # contributes its full width, and the current cell contributes half.
        result[0] += mu * dx * (np.cumsum(photon, axis=-1) - 0.5 * photon)
        result[1] -= gamma0 * photon
        return result

    loss_rate = max(-mu * retained[0], gamma0)
    step_limit = min(max_step, 1 / loss_rate) if loss_rate > 0 else max_step
    state = np.repeat(np.eye(2)[:, :, None], cells, axis=2)
    counts = np.empty((len(times), 2, 2))
    previous = 0.0
    for index, length in enumerate(times):
        interval = length - previous
        if interval > 0:
            steps = math.ceil(interval / step_limit)
            step = interval / steps
            for _ in range(steps):
                k1 = derivative(state)
                k2 = derivative(state + (step / 2) * k1)
                k3 = derivative(state + (step / 2) * k2)
                k4 = derivative(state + step * k3)
                state += (step / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        counts[index] = state[:, :, -1]
        previous = length
    return counts


def compare(settings, series, cells, max_step):
    """Join direct PDE solutions on two grids to the saved Monte Carlo estimates."""
    model = settings["model"]
    if model["alpha"] != 0:
        raise ValueError("Harris's zero-loss equations require alpha = 0 in the saved run.")
    if (model["fragmentation_kernel"] != "k(u) = mu/u"
            or model["photon_splitting_density"] != "q(u) = 1 (uniform)"):
        raise ValueError("The solver implements k(u) = mu/u and uniform photon splitting.")
    if cells < 4 or cells % 2:
        raise ValueError("Use an even --cells value of at least 4 for the two-grid check.")

    times = sorted(settings["observation_times"])
    rows = []
    for theta in settings["thresholds"]:
        args = (theta, times, model["mu"], model["gamma0"])
        coarse = solve_threshold(*args, cells=cells // 2, max_step=max_step)
        fine = solve_threshold(*args, cells=cells, max_step=max_step)
        for initial in settings["initial_types"]:
            i = TYPES.index(initial)
            for j, counted in enumerate(TYPES):
                observations = series[initial, counted, theta]
                for k, (length, mean, se) in enumerate(observations):
                    pde = fine[k, i, j]
                    difference = mean - pde
                    rows.append({
                        "initial_type": initial, "counted_type": counted,
                        "threshold": theta, "track_length": length,
                        "estimated_count": mean, "standard_error": se,
                        "pde_count": pde, "mc_minus_pde": difference,
                        "difference_in_se": difference / se if se > 0 else None,
                        "coarse_pde_count": coarse[k, i, j],
                        "pde_cells": cells, "pde_max_step": max_step,
                    })
    return rows


def main():
    from harris_plot import save_comparison_figure

    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=directory / "counts_settings.json",
                        help="saved settings identifying the companion Monte Carlo CSV")
    parser.add_argument("--output-dir", type=Path, default=directory)
    parser.add_argument("--cells", type=int, default=4096, help="fine grid cells per threshold")
    parser.add_argument("--max-step", type=float, default=0.05, help="maximum RK4 length step")
    args = parser.parse_args()
    settings, series = load_counts(None, args.settings, reference_layout=False)
    rows = compare(settings, series, args.cells, args.max_step)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "harris_pde_comparison"
    save_comparison_figure(rows, stem.with_suffix(".pdf"), settings)
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    positive = [r for r in rows if r["track_length"] > 0]
    measured = [r for r in positive if r["standard_error"] > 0]
    within = sum(abs(r["difference_in_se"]) <= 1.96 for r in measured)
    grid_change = max(abs(r["pde_count"] - r["coarse_pde_count"]) for r in rows)
    print(f"Fine/coarse grids: {args.cells}/{args.cells // 2} cells. "
          f"Maximum absolute shift: {grid_change:.5g} particles.")
    if measured:
        shift_se = max(abs(r["pde_count"] - r["coarse_pde_count"]) / r["standard_error"]
                       for r in measured)
        print(f"Largest grid shift in Monte Carlo SE units: {shift_se:.4g}.")
        print(f"Within the pointwise 95% intervals: {within}/{len(measured)} "
              f"positive-length rows with positive SE.")
    if len(positive) > len(measured):
        print(f"Positive-length rows with zero sample SE: {len(positive) - len(measured)}.")
    print(f"Saved {stem.with_suffix('.csv')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
