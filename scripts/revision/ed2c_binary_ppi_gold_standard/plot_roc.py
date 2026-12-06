"""Render Extended Data Fig. 2c from the bundled curves and statistics."""

import argparse
from math import isclose
from pathlib import Path

from matplotlib.figure import Figure

from ..common.tables import area, load_curves, read_csv

RESULTS = Path(__file__).resolve().parent / "results"
METHODS = {
    "mint": ("MINT", "#5583A3"),
    "reclip_anchor": ("ReCLIP", "#9C7EBB"),
    "plmda_ppi": ("PLMDA-PPI", "#79A965"),
    "pplm_ppi": ("PPLM-PPI", "#E39A25"),
}


def make_figure():
    rows = {row["method"]: row for row in read_csv(RESULTS / "auroc_common_set.csv")}
    curves = load_curves(RESULTS / "roc_common_set.csv.gz")
    comparison, = read_csv(RESULTS / "comparison_common_set.csv")
    if set(rows) != set(METHODS) or set(curves) != set(METHODS):
        raise ValueError("The ROC inputs must contain the four reported methods")

    figure = Figure(figsize=(5.2, 4.3), layout="constrained")
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], color="0.65", linestyle=":", linewidth=1, zorder=1)
    for method, (label, color) in METHODS.items():
        row = rows[method]
        points = curves[method]
        auc, low, high = (float(row[key]) for key in ("auroc", "ci_lower", "ci_upper"))
        if not isclose(area(points), auc, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"ROC area differs from the result table for {method}")
        legend = f"{label} {auc:.3f} [{low:.3f}, {high:.3f}]"
        ax.plot(*points.T, color=color, linewidth=1.7, label=legend)

    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
           ylabel="True positive rate", title="Binary PPI prediction")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="AUROC [95% CI]", loc="lower right", frameon=False, fontsize=8)
    ax.text(0.05, 0.94, f"P = {comparison['p_figure_label']}", transform=ax.transAxes,
            va="top", fontsize=9)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure = make_figure()
    figure.savefig(args.out_dir / "extended_data_figure_2c.pdf")
    figure.savefig(args.out_dir / "extended_data_figure_2c.png", dpi=200)


if __name__ == "__main__":
    main()
