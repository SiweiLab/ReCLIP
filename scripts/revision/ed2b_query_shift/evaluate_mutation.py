"""Recompute the mutation query-shift AUROCs from fixed-classifier scores."""

import argparse
from pathlib import Path

import numpy as np

from ..common.metrics import RankedScores, holm_log, macro_auc, wald_log_p
from ..common.tables import read_csv, write_csv
from ..evaluate_multiclass import load_predictions
from ..folds import ROW_KEYS

METHODS = ("shift_m5", "shift_m2", "shift_m1", "shift_0", "shift_p1", "shift_p2", "shift_p5")
OFFSETS = (-5, -2, -1, 0, 1, 2, 5)
IDENTITY = ("target_protein", "position", "reference_aa", "alternate_aa", "partner_protein")
ELIGIBLE_ROWS = Path(__file__).resolve().parent / "mutation_fixed_classifier_shift/data/eligible_rows.csv.gz"


def scores_in_manifest_order(path):
    keys, y, folds, p = load_predictions(path, METHODS)
    order = np.argsort([int(key) for key in keys])
    keys = [keys[i] for i in order]
    y, folds, p = y[order], folds[order], p[:, order]
    if keys != [r["row_index"] for r in read_csv(ELIGIBLE_ROWS)]:
        raise ValueError("Use the recorded 55,417 common evaluation rows")
    manifest = {r["row_index"]: r for r in read_csv(ROW_KEYS)}
    unique, groups = {}, []
    for key, label, fold in zip(keys, y, folds):
        source = manifest[key]
        if int(source["label"]) != label or int(source["mutation_random_10fold"]) != fold:
            raise ValueError(f"Label or fold mismatch for row {key}")
        key = tuple(source[k] for k in IDENTITY)
        groups.append(unique.setdefault(key, len(unique)))
    sizes = np.bincount(groups)
    grouped = []
    for scores in p:
        sums = np.zeros((len(sizes), scores.shape[1]))
        np.add.at(sums, groups, scores)
        grouped.append((sums / sizes[:, None])[groups])
    return y, grouped


def evaluate(path, draws=200):
    y, probabilities = scores_in_manifest_order(path)
    plans = [[RankedScores(y == k, scores[:, k]) for k in range(4)] for scores in probabilities]

    def estimate(weights):
        return [macro_auc([rank.roc(weights) for rank in plan]) for plan in plans]

    observed = np.asarray(estimate(np.ones(len(y))))
    samples = []
    for shard, start in enumerate(range(0, draws, 1000)):
        rng = np.random.default_rng(np.random.SeedSequence([2026120402, 1, shard]))
        for _ in range(min(1000, draws - start)):
            values = estimate(np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y)))
            if np.isfinite(values).all():
                samples.append(values)
    sampled = np.asarray(samples)
    if len(sampled) < 2:
        raise ValueError("At least two bootstrap draws must have defined AUROCs")
    zero = OFFSETS.index(0)
    rows, logs, contrasts = [], [], []
    for i, offset in enumerate(OFFSETS):
        lo, hi = np.percentile(sampled[:, i], [2.5, 97.5])
        row = dict(shift=METHODS[i], offset=offset, n=len(y), auroc=observed[i], ci_low=lo,
                   ci_high=hi, delta="", p_raw="", log_p_raw="", p_holm_within_panel="",
                   attempted_bootstrap=draws, valid_bootstrap=len(sampled))
        if offset:
            difference = observed[i] - observed[zero]
            se = (sampled[:, i] - sampled[:, zero]).std(ddof=1)
            log_p = wald_log_p(difference, se)
            row.update(delta=difference, p_raw=np.exp(log_p), log_p_raw=log_p)
            logs.append(log_p)
            contrasts.append(row)
        rows.append(row)
    for row, log_p in zip(contrasts, holm_log(logs)):
        row["p_holm_within_panel"] = np.exp(log_p)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=200)
    args = parser.parse_args()
    if args.bootstrap_draws < 2:
        parser.error("Use at least two bootstrap draws")
    write_csv(args.out, evaluate(args.scores, args.bootstrap_draws))


if __name__ == "__main__":
    main()
