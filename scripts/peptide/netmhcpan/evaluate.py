"""Evaluate paired scores by allele using the matched test index."""

import argparse
from pathlib import Path

import numpy as np

from ...common.metrics import holm_log, wald_log_p
from ...common.tables import read_csv, write_csv
from .overlap_filter import ALLELES

DRAWS = 200
SEED = 20261123


def grouped(rows, key):
    groups = {a: {} for a in ALLELES}
    for row in rows:
        allele, index = row["allele"], int(row[key])
        if allele not in groups or index in groups[allele]:
            raise ValueError(f"Unexpected or duplicate key: {allele}, {index}")
        groups[allele][index] = row
    return groups


def load_index(path):
    rows = read_csv(path)
    if any(r["label"] not in ("0", "1") or r["retained"] not in ("0", "1") for r in rows):
        raise ValueError("Labels and retention flags must be binary")
    index = grouped(rows, "row_id")
    for allele, group in index.items():
        if {(x["label"], x["retained"]) for x in group.values()} != {
                ("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")}:
            raise ValueError(f"Missing test stratum for {allele}")
    kept = [r for r in rows if r["retained"] == "1"]
    if (len(rows), len(kept), sum(int(r["label"]) for r in kept)) != (80886, 70372, 3396):
        raise ValueError("Test index does not match the expected comparison cohort")
    return index


def weighted_auc(labels, scores):
    """Cache score ranks. Tied positive–negative pairs contribute one half."""
    _, ranks = np.unique(scores, return_inverse=True)
    pos = labels == 1
    size = int(ranks.max()) + 1

    def auc(weights):
        p = np.bincount(ranks[pos], weights=weights[pos], minlength=size)
        n = np.bincount(ranks[~pos], weights=weights[~pos], minlength=size)
        return float(p @ (np.cumsum(n) - 0.5 * n) / (p.sum() * n.sum()))

    return auc


def bootstrap(labels, keep, scores, seed):
    metrics = [weighted_auc(labels[keep], s) for s in scores.T]
    weights = np.ones(len(labels))
    yield [metric(weights[keep]) for metric in metrics]
    # Preserve the original random stream across all four strata. Only retained
    # rows contribute to either AUROC, with identical weights for both methods.
    strata = [np.flatnonzero((labels == y) & (keep == k))
              for y in (0, 1) for k in (False, True)]
    probs = [np.full(len(ix), 1 / len(ix)) for ix in strata]
    rng = np.random.RandomState(seed)
    for _ in range(DRAWS):
        for ix, prob in zip(strata, probs):
            weights[ix] = rng.multinomial(len(ix), prob)
        yield [metric(weights[keep]) for metric in metrics]


def evaluate(index, scores):
    output = []
    for i, allele in enumerate(ALLELES):
        group = index[allele]
        keys = sorted(group)
        labels = np.array([int(group[k]["label"]) for k in keys])
        keep = np.array([group[k]["retained"] == "1" for k in keys])
        selected = [k for k in keys if group[k]["retained"] == "1"]
        if set(selected) != scores[allele].keys():
            raise ValueError(f"Score keys must match the retained rows for {allele}")
        pairs = np.array([(float(scores[allele][k]["reclip_score"]),
                           float(scores[allele][k]["affinity_nm"])) for k in selected])
        if (not np.isfinite(pairs).all() or (pairs[:, 1] <= 0).any()
                or (pairs[:, 0] < 0).any() or (pairs[:, 0] > 1).any()):
            raise ValueError(f"Invalid probabilities or affinities for {allele}")
        pairs[:, 1] = -np.log10(pairs[:, 1])
        for draw, (r, n) in enumerate(bootstrap(labels, keep, pairs, SEED + i)):
            output.append(dict(allele=allele, draw=draw, reclip_auroc=r, netmhcpan_auroc=n))
    return output


def summarize(index, draws):
    by_allele = grouped(draws, "draw")
    results, log_p = [], []
    for i, allele in enumerate(ALLELES):
        rows = by_allele[allele]
        if set(rows) != set(range(DRAWS + 1)):
            raise ValueError(f"Expected observed AUROCs and {DRAWS} draws for {allele}")
        values = np.array([[float(rows[j][k]) for k in ("reclip_auroc", "netmhcpan_auroc")]
                           for j in range(DRAWS + 1)])
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"Invalid AUROC for {allele}")
        r, n = values[0]
        samples = values[1:]
        delta = samples[:, 0] - samples[:, 1]
        low, high = np.quantile(np.column_stack((samples, delta)), [0.025, 0.975], axis=0)
        se = float(np.std(delta, ddof=1))
        log_p.append(wald_log_p(r - n, se))
        kept = [row for row in index[allele].values() if row["retained"] == "1"]
        results.append(dict(
            allele=allele, n=len(kept), positives=sum(int(row["label"]) for row in kept),
            reclip_auroc=r, reclip_ci_low=low[0], reclip_ci_high=high[0],
            netmhcpan_auroc=n, netmhcpan_ci_low=low[1], netmhcpan_ci_high=high[1],
            delta=r - n, delta_ci_low=low[2], delta_ci_high=high[2],
            bootstrap_se=se, bootstrap_n=DRAWS, seed=SEED + i, p_raw=np.exp(log_p[-1])))
    for row, p in zip(results, np.exp(holm_log(log_p))):
        row["p_holm"] = p
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Output summary CSV")
    parser.add_argument("--index", type=Path, required=True, help="Test index from overlap_filter")
    parser.add_argument("--scores", type=Path, required=True, help="Paired scores for retained rows")
    parser.add_argument("--save-draws", type=Path, help="Optional output for paired bootstrap AUROCs")
    args = parser.parse_args()
    index = load_index(args.index)
    draws = evaluate(index, grouped(read_csv(args.scores), "row_id"))
    results = summarize(index, draws)
    if args.save_draws:
        write_csv(args.save_draws, draws)
    write_csv(args.out, results)


if __name__ == "__main__":
    main()
