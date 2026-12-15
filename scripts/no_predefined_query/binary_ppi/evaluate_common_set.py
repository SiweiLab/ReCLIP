"""Evaluate four score files on the fixed PPI test cohort."""

import argparse
from pathlib import Path

import numpy as np

from ...common.metrics import RankedScores, wald_log_p
from ...common.tables import read_csv, write_csv

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "no_predefined_query" / "binary_ppi"
METHODS = ("reclip_anchor", "mint", "plmda_ppi", "pplm_ppi")
BOOTSTRAP_DRAWS = 200
BOOTSTRAP_SEED = 42


def pair(row):
    return tuple(sorted((row["protein_a"], row["protein_b"])))


def load_scores(path):
    values = {}
    for row in read_csv(path):
        key, score = pair(row), float(row["score"])
        if key in values or not 0 <= score <= 1:
            raise ValueError(f"Duplicate pair or invalid score in {path}: {key}")
        values[key] = (int(row["label"]), score)
    return values


def bootstrap_auroc(labels, scores):
    """Use the same record weights for each method in a paired draw."""
    if not np.isin(labels, (0, 1)).all() or len(np.unique(labels)) != 2:
        raise ValueError("AUROC requires binary labels with both classes")
    ranks = [RankedScores(labels, np.asarray(scores_by_method)) for scores_by_method in scores]

    def estimate(weights):
        values = []
        for rank in ranks:
            positive, negative = rank.groups(weights)
            n_positive, n_negative = positive.sum(), negative.sum()
            wins = np.dot(positive, n_negative - np.cumsum(negative) + 0.5 * negative)
            values.append(wins / (n_positive * n_negative))
        return values

    n = len(labels)
    observed = np.asarray(estimate(np.ones(n, dtype=int)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    uniform = np.full(n, 1 / n)
    positive = labels == 1
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        weights = rng.multinomial(n, uniform)
        n_positive = weights[positive].sum()
        if 0 < n_positive < n:
            draws.append(estimate(weights))
    if len(draws) < 2:
        raise ValueError("At least two bootstrap draws must contain both classes")
    return observed, np.asarray(draws)


def evaluate(paths, common_path):
    files = {name: load_scores(paths[name]) for name in METHODS}
    keys = sorted(pair(row) for row in read_csv(common_path))
    full = files["reclip_anchor"]
    if len(keys) != 40622 or len(set(keys)) != len(keys) or len(full) != 52048:
        raise ValueError("The common and full test sets must contain 40,622 and 52,048 unique pairs")
    if any(not set(keys).issubset(values) for values in files.values()):
        raise ValueError("All four methods must cover the fixed common set")
    # The original evaluation order fixes which seeded weights attach to each pair.
    with np.load(DATA_DIR / "bootstrap_pair_order.npz", allow_pickle=False) as order:
        keys = [keys[i] for i in order["common"]]
        full_keys = sorted(full)
        full_keys = [full_keys[i] for i in order["full"]]
    labels = np.asarray([full[key][0] for key in keys])
    if labels.sum() != 20390 or any(files[m][k][0] != full[k][0] for m in METHODS for k in keys):
        raise ValueError("Labels disagree with the common test set")
    scores = [[files[method][key][1] for key in keys] for method in METHODS]
    aucs, draws = bootstrap_auroc(labels, scores)
    shared = []
    for i, method in enumerate(METHODS):
        lo, hi = np.percentile(draws[:, i], [2.5, 97.5])
        shared.append(dict(method=method, n=len(keys), n_positive=labels.sum(),
                           n_negative=len(keys)-labels.sum(), auroc=aucs[i], ci_lower=lo, ci_upper=hi))
    a, b = METHODS.index("mint"), METHODS.index("reclip_anchor")
    delta = aucs[a] - aucs[b]
    difference = draws[:, a] - draws[:, b]
    lo, hi = np.percentile(difference, [2.5, 97.5])
    se = difference.std(ddof=1)
    p_raw = np.exp(wald_log_p(delta, se))
    contrast = dict(reference="mint", comparator="reclip_anchor", method="paired_bootstrap_wald",
                    delta=delta, difference_ci_low=lo, difference_ci_high=hi,
                    standard_error=se, p_raw=p_raw, p_figure_label=f"{p_raw:.2e}")
    full_labels, full_scores = np.asarray([full[key] for key in full_keys]).T
    if full_labels.sum() != 26024 or not np.isin(full_labels, (0, 1)).all():
        raise ValueError("ReCLIP full-test labels differ from the benchmark")
    auc, full_draws = bootstrap_auroc(full_labels, [full_scores])
    lo, hi = np.percentile(full_draws[:, 0], [2.5, 97.5])
    complete = dict(method="reclip_anchor", n=len(full), n_positive=int(full_labels.sum()),
                    n_negative=len(full)-int(full_labels.sum()), auroc=auc[0], ci_lower=lo, ci_upper=hi)
    return shared, complete, contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for method in METHODS:
        parser.add_argument("--" + method.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--common-set", type=Path, default=DATA_DIR / "common_eval_set_40622.csv.gz")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    shared, full, contrast = evaluate(vars(args), args.common_set)
    write_csv(args.out_dir / "auroc_common_set.csv", shared)
    write_csv(args.out_dir / "reclip_full_test_auroc.csv", [full])
    write_csv(args.out_dir / "comparison_common_set.csv", [contrast])


if __name__ == "__main__":
    main()
