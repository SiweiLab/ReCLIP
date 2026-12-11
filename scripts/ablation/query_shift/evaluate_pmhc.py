"""Recompute allelic AUROCs and paired DeLong intervals from pMHC scores."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ...common.metrics import delong, delong_interval, holm_log, paired_delong
from ...common.tables import read_csv, write_csv

OFFSETS = (-2, -1, 0, 1, 2)
ALLELES = ("HLA-A*02:02", "HLA-B*40:02", "HLA-C*05:01",
           "HLA-A*32:01", "HLA-B*38:01", "HLA-C*03:03")


def evaluate(path):
    by_allele = defaultdict(dict)
    for row in read_csv(path):
        allele, key = row["allele"], row["row_id"]
        if key in by_allele[allele]:
            raise ValueError(f"Duplicate pMHC row for {allele}: {key}")
        by_allele[allele][key] = row
    if set(by_allele) != set(ALLELES):
        raise ValueError("Expected the six held-out class I alleles")
    output, contrasts, logs = [], [], []
    for allele in ALLELES:
        table = list(by_allele[allele].values())
        labels = np.asarray([int(r["label"]) for r in table])
        scores = np.asarray([[float(r[f"score_{offset}"]) for r in table] for offset in OFFSETS])
        if (scores < 0).any() or (scores > 1).any():
            raise ValueError("pMHC scores must be probabilities")
        aucs, covariance = delong(labels, scores)
        for i, offset in enumerate(OFFSETS):
            lo, hi = delong_interval(aucs[i], covariance[i, i])
            row = dict(allele=allele, offset=offset, n=len(labels), auroc=aucs[i],
                       ci_low=lo, ci_high=hi, delta="", difference_ci_low="",
                       difference_ci_high="", p_raw="", p_adjusted="", holm_family=24)
            if offset:
                delta, _, lo, hi, log_p = paired_delong(aucs, covariance, i, OFFSETS.index(0))
                row.update(delta=delta, difference_ci_low=lo, difference_ci_high=hi, p_raw=np.exp(log_p))
                contrasts.append(row)
                logs.append(log_p)
            output.append(row)
    for row, log_p in zip(contrasts, holm_log(logs)):
        row["p_adjusted"] = np.exp(log_p)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_csv(args.out, evaluate(args.scores))


if __name__ == "__main__":
    main()
