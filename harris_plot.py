"""Plot direct solutions of the Harris count equations alongside spine estimates.

Run python harris_plot.py to make the two monochrome PDFs from the saved comparison CSV.
"""

import argparse
import csv
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from plot_counts import PANELS, STYLES, make_figure


def save_comparison_figure(rows, filename, settings=None):
    """Save the count curves and their differences in Monte Carlo standard errors."""
    series = defaultdict(list)
    for row in rows:
        key = row["initial_type"], row["counted_type"], float(row["threshold"])
        series[key].append(tuple(float(row[name]) for name in (
            "track_length", "pde_count", "estimated_count", "standard_error"
        )))
    if not series:
        raise ValueError("The comparison figure needs at least one observation.")

    types = ("electron", "photon")
    starters = [i for i in types if any(key[0] == i for key in series)]
    counted = [j for j in types if any(key[1] == j for key in series)]
    thresholds = sorted({key[2] for key in series}, reverse=True)
    palette = [color for color, _ in STYLES]
    palette.extend(["#CC79A7", "#332288", "#8C510A", "#666666"])
    markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
    styles = {
        theta: (palette[k % len(palette)], markers[k % len(markers)])
        for k, theta in enumerate(thresholds)
    }
    legend_columns = min(5, len(thresholds))
    settings_height = 0.24 if settings is not None else 0.0
    header_height = 1.15 + settings_height + 0.26 * ceil(len(thresholds) / legend_columns)
    height = header_height + 3.25 * len(starters) + 0.75
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig = Figure(figsize=(9, height), facecolor="white")
        layout = fig.add_gridspec(
            len(starters), len(counted), left=0.09, right=0.985,
            top=1 - header_height / height, bottom=0.78 / height,
            wspace=0.13, hspace=0.36,
        )
        fig.text(0.09, 1 - 0.27 / height, "Harris cascade equations and spine Monte Carlo",
                 fontsize=16, weight="bold", va="center")
        fig.text(0.09, 1 - 0.55 / height,
                 r"Curves show the PDE count above $\theta E_0$. Markers show Monte Carlo means with approximate pointwise 95% intervals.",
                 fontsize=9.5, va="center")
        if settings is not None:
            model = settings["model"]
            fig.text(0.09, 1 - 0.79 / height,
                     rf"$\mu={model['mu']:g},\ \gamma_0={model['gamma0']:g},\ \alpha=0$"
                     f"     {settings['histories_per_initial_type']:,} histories per starting type",
                     fontsize=9, color="0.25", va="center")
        handles = [
            Line2D([], [], color=color, marker=marker, markerfacecolor="white",
                   markersize=4, linewidth=1.6, label=rf"$\theta={theta:g}$")
            for theta, (color, marker) in styles.items()
        ]
        fig.legend(handles=handles, loc="upper left",
                   bbox_to_anchor=(0.09, 1 - (0.70 + settings_height) / height), borderaxespad=0,
                   ncols=legend_columns, frameon=False, columnspacing=2.1)

        count_axes = []
        residual_axes = []
        for r, initial in enumerate(starters):
            for c, particle in enumerate(counted):
                pair = layout[r, c].subgridspec(2, 1, height_ratios=(3.0, 1.0), hspace=0.08)
                ax = fig.add_subplot(pair[0], sharex=count_axes[0] if count_axes else None,
                                     sharey=count_axes[0] if count_axes else None)
                residual = fig.add_subplot(pair[1], sharex=ax,
                                           sharey=residual_axes[0] if residual_axes else None)
                count_axes.append(ax)
                residual_axes.append(residual)
                ax.set_title(f"{initial.capitalize()} start, counting {particle}s",
                             loc="left", fontsize=10.5, weight="bold")
                ax.tick_params(labelbottom=False)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
                residual.axhspan(-1.96, 1.96, color="0.92", zorder=0)
                residual.axhline(0, color="0.55", lw=0.65, zorder=1)
                for theta, (color, marker) in styles.items():
                    values = sorted(series.get((initial, particle, theta), []))
                    if not values:
                        continue
                    times, predicted, _, _ = zip(*values)
                    ax.plot(times, predicted, color=color, linewidth=1.5)
                    # Keep intervals legible while retaining both endpoints.
                    stride = max(1, ceil((len(values) - 1) / 12))
                    sampled = values[::stride]
                    if (len(values) - 1) % stride:
                        sampled.append(values[-1])
                    ax.errorbar([t for t, *_ in sampled], [m for _, _, m, _ in sampled],
                                yerr=[1.96 * se for _, _, _, se in sampled],
                                linestyle="none", color=color, marker=marker, mfc="white",
                                ms=3.7, mew=0.85, capsize=2, elinewidth=0.8)
                    deviations = [
                        (mean - pde) / se if isfinite(se) and se > 0 else float("nan")
                        for _, pde, mean, se in values
                    ]
                    residual.plot(times, deviations, color=color, marker=marker,
                                  ms=2.1, lw=0.65, alpha=0.85)

                if c == 0:
                    ax.set_ylabel("Expected count")
                    residual.set_ylabel("Diff. / SE")
                if r == len(starters) - 1:
                    residual.set_xlabel(r"Track length $\ell$")
                for subplot in (ax, residual):
                    subplot.spines[["top", "right"]].set_visible(False)
                    subplot.spines[["left", "bottom"]].set_color("0.62")
                    subplot.tick_params(length=2.5, color="0.55", labelsize=8,
                                        labelleft=(c == 0))
                ax.grid(axis="y", linewidth=0.5, color="0.88")
                ax.set_axisbelow(True)

        residual_limit = max(abs(bound) for bound in residual_axes[0].get_ylim())
        residual_axes[0].set_ylim(-residual_limit, residual_limit)
        residual_axes[0].yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, symmetric=True))
        fig.text(0.09, 0.16 / height,
                 "Lower panels show (Monte Carlo mean − PDE count) / Monte Carlo SE wherever SE is positive. "
                 "Shading marks ±1.96.",
                 fontsize=8, color="0.25")
        fig.savefig(filename, dpi=200)


def save_simple_figures(csv_path, output_dir):
    """Draw the Harris curves and the overlay in the original four-panel layout."""
    series = defaultdict(list)
    with Path(csv_path).open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = row["initial_type"], row["counted_type"], float(row["threshold"])
            series[key].append(tuple(float(row[field]) for field in
                                     ("track_length", "estimated_count", "standard_error", "pde_count")))
    thresholds = list(dict.fromkeys(theta for _, _, theta in series))
    expected = {(initial, counted, theta) for _, initial, counted in PANELS for theta in thresholds}
    if len(thresholds) != 3 or set(series) != expected:
        raise ValueError("The reference layout needs both starting and counted types and three thresholds.")
    predictions = {}
    times = None
    for key, values in series.items():
        values.sort(key=lambda row: row[0])
        lengths = [row[0] for row in values]
        if times is None:
            times = lengths
        if lengths != times or len(set(lengths)) < 2:
            raise ValueError("All curves must share the same grid of at least two distinct lengths.")
        predictions[key] = [row[3] for row in values]
    settings = {"observation_times": times, "thresholds": thresholds}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    markers = ("o", "s", "^")
    with mpl.rc_context({"pdf.fonttype": 42}):
        figure = make_figure(settings, series, simple=True, predictions=predictions)
        legend = figure.legends[0]
        subject = ("Rows start from an electron or photon. "
                   "Columns count electrons or photons, in that order.")
        legend.set_title("Harris PDE curves", prop={"size": 9})
        figure.savefig(output_dir / "harris_pde_simple.pdf",
                       metadata={"Title": "Harris PDE curves", "Subject": subject})

        legend.set_title("Harris PDE curves     ·     Open markers show Monte Carlo means",
                         prop={"size": 9})
        for handle, marker in zip(legend.legend_handles, markers):
            handle.set_marker(marker)
            handle.set_markersize(3.6)
            handle.set_markerfacecolor("white")
            handle.set_markeredgewidth(0.7)
        # Use the same selected lengths on all curves. The initial values are exact.
        stride = max(1, ceil((len(times) - 1) / 12))
        indices = list(range(0, len(times), stride))
        if indices[-1] != len(times) - 1:
            indices.append(len(times) - 1)
        indices = [i for i in indices if times[i] > 0]
        for ax, (_, initial, counted) in zip(figure.axes, PANELS):
            for theta, marker in zip(thresholds, markers):
                values = series[initial, counted, theta]
                ax.plot([times[i] for i in indices], [values[i][1] for i in indices],
                        linestyle="none", marker=marker, markersize=3.6, color="black",
                        markerfacecolor="white", markeredgewidth=0.7, clip_on=False)
        figure.savefig(output_dir / "harris_pde_comparison_simple.pdf",
                       metadata={"Title": "Harris PDE and Monte Carlo means", "Subject": subject})
    from matplotlib import pyplot as plt
    plt.close(figure)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=directory / "harris_pde_comparison.csv")
    parser.add_argument("--output-dir", type=Path, help="save PDFs here (default: beside the input CSV)")
    args = parser.parse_args()
    save_simple_figures(args.input, args.output_dir or args.input.parent)
