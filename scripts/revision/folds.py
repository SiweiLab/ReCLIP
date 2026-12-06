"""Load the revision's recorded mutation splits by stable row index."""

import argparse
from pathlib import Path

import numpy as np

from .common.tables import read_csv

ROOT = Path(__file__).resolve().parent
ROW_KEYS = ROOT / "data/mutation_row_keys.csv.gz"
PROTOCOLS = ("mutation_random_10fold", "group_5fold", "unseen_pair_10fold", "unseen_protein_10fold")


def read_folds(protocol):
    if protocol in ("mutation_random_10fold", "group_5fold"):
        path = (ROW_KEYS if protocol == "mutation_random_10fold"
                else ROOT / "fig5_ablation/partner_dependent_subset/partner_dependent_1679.csv")
        records = read_csv(path)
        rows = np.array([int(r["row_index"]) for r in records])
        labels = np.array([int(r[protocol]) for r in records])
        return {int(f): {"train": rows[labels != f], "test": rows[labels == f],
                         "excluded": np.empty(0, dtype=int)} for f in np.unique(labels)}

    file = {"unseen_pair_10fold": "unseen_pair_fold_indices.csv.gz",
            "unseen_protein_10fold": "unseen_protein_fold_indices.csv.gz"}[protocol]
    split = {f: {part: [] for part in ("train", "test", "excluded")} for f in range(10)}
    for row in read_csv(ROOT / "ed3_generalization/data" / file):
        split[int(row["fold"])][row["partition"]].append(int(row["row_index"]))
    return {f: {part: np.asarray(index, dtype=int) for part, index in bins.items()}
            for f, bins in split.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=PROTOCOLS)
    args = parser.parse_args()
    folds = read_folds(args.protocol)
    print("fold,train,test,excluded")
    for f, indices in folds.items():
        print(f, *(len(indices[part]) for part in ("train", "test", "excluded")), sep=",")


if __name__ == "__main__":
    main()
