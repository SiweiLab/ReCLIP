"""Join ten neural-model test folds into a single residue-score archive."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np


def assemble(records, fits, method):
    with gzip.open(records, "rt", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["pair_id"])
    ids = [row["pair_id"] for row in rows]
    indices = {key: i for i, key in enumerate(ids)}
    if not rows or len(indices) != len(ids):
        raise ValueError("Expected distinct record IDs")
    folds = np.array([int(row["random_ppi_10fold"]) for row in rows])
    if set(folds) != set(range(10)):
        raise ValueError("Expected test assignments for folds 0 through 9")
    arrays = {"pair_ids": np.asarray(ids)}
    for side in "ab":
        lengths = np.array([int(row[f"length_{side}"]) for row in rows], dtype=np.int64)
        if np.any(lengths <= 0):
            raise ValueError("Nonpositive chain length")
        offsets = np.r_[0, np.cumsum(lengths)]
        arrays[f"offsets_{side}"] = offsets
        arrays[f"scores_{side}"] = np.empty(offsets[-1], dtype=np.float32)

    for k in range(10):
        path = fits / f"fold_{k}" / "test_scores.npz"
        with np.load(path, allow_pickle=False) as fold:
            if fold["method"].item() != method or fold["test_fold"].item() != k:
                raise ValueError(f"Method or fold differs in {path}")
            fold_ids = fold["pair_ids"].tolist()
            expected = {ids[i] for i in np.flatnonzero(folds == k)}
            if len(fold_ids) != len(expected) or set(fold_ids) != expected:
                raise ValueError(f"Test IDs differ from assigned fold {k}")
            dest = np.array([indices[key] for key in fold_ids])
            for side in "ab":
                scores = fold[f"scores_{side}"]
                offsets = fold[f"offsets_{side}"]
                out = arrays[f"offsets_{side}"]
                if (scores.ndim != 1 or scores.dtype != np.float32 or
                        not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
                    raise ValueError(f"Invalid chain {side} probabilities in {path}")
                if (offsets.shape != (len(dest) + 1,) or offsets.dtype.kind not in "iu"
                        or offsets[0] != 0 or offsets[-1] != scores.size
                        or not np.array_equal(np.diff(offsets), out[dest + 1] - out[dest])):
                    raise ValueError(f"Invalid chain {side} residue offsets in {path}")
                for j, i in enumerate(dest):
                    arrays[f"scores_{side}"][out[i]:out[i+1]] = scores[offsets[j]:offsets[j+1]]
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_records = Path(__file__).resolve().parents[3] / "data/no_predefined_query/interface_residue/records.csv.gz"
    parser.add_argument("--records", type=Path, default=default_records)
    parser.add_argument("--fits", type=Path, required=True, help="Directory with fold_0 through fold_9")
    parser.add_argument("--method", choices=["reclip_mlp", "sppider_seq"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="New score archive")
    args = parser.parse_args()
    arrays = assemble(args.records, args.fits, args.method)
    with args.output.open("xb") as handle:
        try:
            np.savez_compressed(handle, **arrays)
        except BaseException:
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
