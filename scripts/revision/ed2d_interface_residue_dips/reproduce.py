"""Reproduce Extended Data Fig. 2d from the six sets of residue predictions."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
GRID = np.linspace(0.0, 1.0, 401)
METHODS = {
    "reclip_mlp": ("ReCLIP", "#9c7fb8"),
    "alphafold3": ("AlphaFold 3", "#6aa6c9"),
    "sppider_seq": ("SPPIDER-seq", "#d89a3c"),
    "pplm_contact": ("PPLM-Contact", "#4fa3a0"),
    "plmda_ppi": ("PLMDA-PPI", "#8c9bab"),
    "msa_pairformer": ("MSA Pairformer", "#bdbdbd"),
}


def read_records(path):
    labels = {}
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["pair_id"]
            if key in labels:
                raise ValueError(f"Duplicate DIPS-Plus record {key}")
            chains = []
            for side in ("a", "b"):
                text = row[f"labels_{side}"]
                if len(text) != int(row[f"length_{side}"]) or not text or set(text) - {"0", "1"}:
                    raise ValueError(f"Invalid labels for {key} chain {side}")
                chains.append(np.frombuffer(text.encode("ascii"), dtype=np.uint8) - 48)
            labels[key] = chains
    return labels


def shared_ids(data, labels):
    common = set(labels)
    for method in METHODS:
        with np.load(data / "scores" / f"{method}.npz", allow_pickle=False) as archive:
            ids = archive["pair_ids"].tolist()
        if len(set(ids)) != len(ids) or not set(ids).issubset(labels):
            raise ValueError(f"Duplicate or unknown record ID in {method}")
        common.intersection_update(ids)
    if not common:
        raise ValueError("The score archives have no records in common")
    return sorted(common)


def chain_roc(labels, scores):
    """Empirical AUROC with half credit for ties; interpolate TPR only for plotting."""
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Score vector has invalid values or does not match chain length")
    positives = int(labels.sum())
    negatives = labels.size - positives
    if not positives or not negatives:
        return np.nan, None
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])) + 1, len(labels)]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends - 1]
    fp = ends - tp
    pos_group = np.diff(np.r_[0, tp])
    neg_group = np.diff(np.r_[0, fp])
    area = np.dot(pos_group, negatives - fp + neg_group / 2) / (positives * negatives)
    curve = np.interp(GRID, np.r_[0.0, fp / negatives], np.r_[0.0, tp / positives])
    return area, curve


def score_method(path, labels, common):
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["pair_ids"].tolist()
        positions = {key: i for i, key in enumerate(ids)}
        areas = np.full((len(common), 2), np.nan)
        curve_sum = np.zeros_like(GRID)
        for col, side in enumerate(("a", "b")):
            offsets = archive[f"offsets_{side}"]
            scores = archive[f"scores_{side}"]
            if (offsets.shape != (len(ids) + 1,) or offsets[0] != 0 or
                    offsets[-1] != len(scores) or np.any(np.diff(offsets) <= 0)):
                raise ValueError(f"Invalid {side} score offsets in {path.name}")
            for i, key in enumerate(common):
                j = positions[key]
                start, stop = offsets[j:j+2]
                area, curve = chain_roc(labels[key][col], scores[start:stop])
                if curve is not None:
                    areas[i, col] = area
                    curve_sum += curve
    count = np.isfinite(areas).sum(axis=1)
    return np.nansum(areas, axis=1), count, curve_sum / count.sum()


def bootstrap(sums, counts):
    """Draw 5,000 paired resamples of whole chain-pair records."""
    n = len(counts)
    rng = np.random.default_rng(42)
    probabilities = np.full(n, 1 / n)
    draws = np.empty((5000, sums.shape[1]))
    with threadpool_limits(limits=2):
        for start in range(0, len(draws), 100):
            weights = rng.multinomial(n, probabilities, size=100).astype(float)
            draws[start:start+100] = (weights @ sums) / (weights @ counts)[:, None]
    return draws


def paired_comparison(points, draws, companions):
    """Report the panel contrast and reproduce the original cutoff-0.5 Holm family."""
    names = list(METHODS)
    i = names.index("reclip_mlp")
    j = max((idx for idx in range(len(names)) if idx != i), key=points.__getitem__)
    if names[j] != "alphafold3":
        raise ValueError("The historical companion tests compare ReCLIP with AlphaFold 3")
    delta = points[i] - points[j]
    se = (draws[:, i] - draws[:, j]).std(ddof=1)
    log_p = np.log(2.0) + log_ndtr(-abs(delta / se))
    with companions.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(s, m) for s in ("random_ppi", "pair_disjoint")
                for m in ("balanced_accuracy", "ap", "precision", "recall", "f1", "auroc")}
    if len(rows) != 11 or {(r["setting"], r["metric"]) for r in rows} != expected - {("random_ppi", "auroc")}:
        raise ValueError("Unexpected companion tests for the historical 12-test family")
    log_ps = np.array([log_p] + [float(r["log_p_raw"]) for r in rows])
    order = np.argsort(log_ps, kind="stable")
    ranked = np.minimum(0.0, np.log(np.arange(len(order), 0, -1)) + log_ps[order])
    adjusted = np.maximum.accumulate(ranked)[np.flatnonzero(order == 0)[0]]
    # This upper bound also verifies the published display for any 12-test Holm family.
    upper_bound = min(0.0, log_p + np.log(len(order)))
    return dict(model_a=names[i], model_b=names[j], delta_auroc=delta, bootstrap_se=se,
                log_p_raw=log_p, log_p_holm_cutoff_0_5=adjusted,
                log_p_holm_upper_bound_12=upper_bound)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_panel(path, rows, curves, comparison):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    fig.subplots_adjust(left=0.14, bottom=0.18, right=0.63, top=0.91)
    ax.set_box_aspect(1)
    ax.plot([0, 1], [0, 1], ":", linewidth=1, color="#898989")
    for row in rows:
        key = row["method"]
        name, color = METHODS[key]
        half_width = (row["ci_high"] - row["ci_low"]) / 2
        legend = f"{name}\n({row['auroc']:.3f} ± {half_width:.3f})"
        ax.plot(np.r_[0, GRID], np.r_[0, curves[key]], color=color, label=legend, linewidth=1.1)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="False positive rate",
           ylabel="True positive rate", xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
    ax.set_title("Interface-residue prediction", loc="left", fontsize=10)
    if comparison["log_p_holm_upper_bound_12"] < -200 * np.log(10):
        p_label = r"$P$<1.0e-200"
    else:
        p_label = f"$P$={np.exp(comparison['log_p_holm_cutoff_0_5']):.2g}"
    ax.text(0.02, 0.965, p_label, transform=ax.transAxes, va="top", fontsize=8.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              fontsize=8.1, handlelength=1.4, labelspacing=0.48)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-scores", action="store_true", required=True,
                        help="Use the supplied out-of-fold and pretrained residue scores")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    labels = read_records(args.data / "records.csv.gz")
    common = shared_ids(args.data, labels)
    sums, curves = [], {}
    counts = None
    for method in METHODS:
        scores, valid, curves[method] = score_method(args.data / "scores" / f"{method}.npz",
                                                      labels, common)
        if counts is not None and not np.array_equal(valid, counts):
            raise ValueError(f"Chain eligibility differs for {method}")
        counts = valid
        sums.append(scores)
    sums = np.stack(sums, axis=1)
    points = sums.sum(axis=0) / counts.sum()
    draws = bootstrap(sums, counts)
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    rows = [dict(split="random_ppi_10fold", method=method, n_pairs=len(common),
                 valid_chains=counts.sum(), auroc=point, ci_low=lo, ci_high=hi)
            for method, point, lo, hi in zip(METHODS, points, lower, upper)]
    rows.sort(key=lambda row: row["auroc"], reverse=True)
    comparison = paired_comparison(points, draws, args.data / "holm_companion_tests_cutoff_0_5.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "auroc_per_chain_mean.csv", rows)
    write_csv(args.output / "roc_per_chain_mean.csv",
              [dict(method=key, fpr=x, mean_tpr=y) for key in METHODS
               for x, y in zip(GRID, curves[key])])
    write_csv(args.output / "auroc_comparison.csv", [comparison])
    plot_panel(args.output / "ed2d_interface_residue.pdf", rows, curves, comparison)
    print(f"{len(common):,} shared records; {counts.sum():,} eligible chains; {args.output}")


if __name__ == "__main__":
    main()
