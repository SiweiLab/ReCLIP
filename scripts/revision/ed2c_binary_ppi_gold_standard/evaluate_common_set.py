"""Evaluate four score files on the fixed Gold Standard PPI test pairs."""

import argparse
from pathlib import Path

import numpy as np

from ..common.metrics import delong, delong_interval, paired_delong
from ..common.tables import read_csv, write_csv

ROOT = Path(__file__).resolve().parent
METHODS = ("reclip_anchor", "mint", "plmda_ppi", "pplm_ppi")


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


def evaluate(paths, common_path):
    files = {name: load_scores(paths[name]) for name in METHODS}
    common_rows = read_csv(common_path)
    keys = sorted(pair(r) for r in common_rows)
    full = files["reclip_anchor"]
    if len(keys) != 40622 or len(set(keys)) != len(keys) or len(full) != 52048:
        raise ValueError("The common and full test sets must contain 40,622 and 52,048 unique pairs")
    if any(not set(keys).issubset(values) for values in files.values()):
        raise ValueError("All four methods must cover the fixed common set")
    labels = np.asarray([full[key][0] for key in keys])
    if labels.sum() != 20390 or any(files[m][k][0] != full[k][0] for m in METHODS for k in keys):
        raise ValueError("Labels disagree with the common test set")
    aucs, cov = delong(labels, [[files[m][key][1] for key in keys] for m in METHODS])
    shared = []
    for i, method in enumerate(METHODS):
        lo, hi = delong_interval(aucs[i], cov[i, i])
        shared.append(dict(method=method, n=len(keys), n_positive=labels.sum(),
                           n_negative=len(keys)-labels.sum(), auroc=aucs[i], ci_lower=lo, ci_upper=hi))
    delta, se, lo, hi, log_p = paired_delong(aucs, cov, METHODS.index("mint"), METHODS.index("reclip_anchor"))
    contrast = dict(reference="mint", comparator="reclip_anchor", method="paired_delong",
                    delta=delta, difference_ci_low=lo, difference_ci_high=hi,
                    standard_error=se, p_raw=np.exp(log_p))
    full_labels, full_scores = np.asarray(list(full.values())).T
    if full_labels.sum() != 26024 or not np.isin(full_labels, (0, 1)).all():
        raise ValueError("ReCLIP full-test labels differ from the benchmark")
    auc, full_cov = delong(full_labels, full_scores)
    lo, hi = delong_interval(auc[0], full_cov[0, 0])
    complete = dict(method="reclip_anchor", n=len(full), n_positive=int(full_labels.sum()),
                    n_negative=len(full)-int(full_labels.sum()), auroc=auc[0], ci_lower=lo, ci_upper=hi)
    return shared, complete, contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for method in METHODS:
        parser.add_argument("--" + method.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--common-set", type=Path, default=ROOT / "data/common_eval_set_40622.csv.gz")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    shared, full, contrast = evaluate(vars(args), args.common_set)
    write_csv(args.out_dir / "auroc_common_set.csv", shared)
    write_csv(args.out_dir / "reclip_full_test_auroc.csv", [full])
    write_csv(args.out_dir / "comparison_common_set.csv", [contrast])


if __name__ == "__main__":
    main()
