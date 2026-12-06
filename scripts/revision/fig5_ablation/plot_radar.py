"""Render Fig. 5d from the bundled one-vs-rest metrics."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ..common.tables import read_csv

RESULTS = Path(__file__).resolve().parent / "results"
OUTCOMES = ("disrupting", "decreasing", "increasing")
METHODS = {
    "reclip": ("ReCLIP", "#9977bc"),
    "queried_residue_only": ("Queried residue", "#71a864"),
    "local_sequence_neighborhood": ("Local-sequence neighborhood", "#6ea6c6"),
    "random_neighborhood": ("Random neighborhood", "#999999"),
}
METRICS = {
    "auroc": "AUROC",
    "average_precision": "AUPRC",
    "precision": "Precision",
    "balanced_accuracy": "Balanced acc.",
    "f1": "F1",
}


def make_figure():
    rows = read_csv(RESULTS / "per_class_metrics.csv")
    values = {(row["outcome"], row["method"], row["metric"]): float(row["estimate"])
              for row in rows}
    expected = {(outcome, method, metric) for outcome in OUTCOMES
                for method in METHODS for metric in METRICS}
    if len(values) != len(rows) or set(values) != expected:
        raise ValueError("Expected one value for every reported outcome, method and metric")
    if any(not 0 <= value <= 1 for value in values.values()):
        raise ValueError("Radar metrics must be between 0 and 1")

    angles = np.linspace(0, 2 * np.pi, len(METRICS) + 1)
    figure = Figure(figsize=(10.5, 3.7))
    axes = figure.subplots(1, len(OUTCOMES), subplot_kw={"projection": "polar"})
    figure.subplots_adjust(left=0.065, right=0.935, bottom=0.24, top=0.82, wspace=0.5)
    for ax, outcome in zip(axes, OUTCOMES):
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set(xticks=angles[:-1], xticklabels=list(METRICS.values()), ylim=(0, 1),
               yticks=(0.25, 0.5, 0.75, 1.0), yticklabels=("25%", "50%", "75%", "100%"))
        ax.set_rlabel_position(180)
        ax.tick_params(axis="x", labelsize=9, pad=6)
        ax.tick_params(axis="y", labelsize=7, labelcolor="0.35")
        ax.set_title(outcome.capitalize(), y=1.19, pad=0)
        for method, (label, color) in METHODS.items():
            series = [values[outcome, method, metric] for metric in METRICS]
            series.append(series[0])
            ax.plot(angles, series, color=color, linewidth=1.5, label=label)
            ax.fill(angles, series, color=color, alpha=0.07)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04),
                  ncol=len(METHODS), frameon=False, fontsize=9)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure = make_figure()
    figure.savefig(args.out_dir / "figure_5d.pdf")
    figure.savefig(args.out_dir / "figure_5d.png", dpi=200)


if __name__ == "__main__":
    main()
