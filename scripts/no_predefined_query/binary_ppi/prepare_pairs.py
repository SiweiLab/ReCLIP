"""Read the fixed Bernett benchmark files in the original experiment order."""

import argparse
from pathlib import Path

from ...common.tables import write_csv
from .train_xgb_binary import SPLITS


def read_pairs(dataset_dir):
    seen = set()
    rows = []
    for split, expected in SPLITS.items():
        before = len(rows)
        for name, label in (("pos", 1), ("neg", 0)):
            with (dataset_dir / f"{split}_{name}_rr.txt").open(encoding="utf-8") as file:
                for line in file:
                    fields = line.split()
                    if not fields:
                        continue
                    a, b = fields
                    key = tuple(sorted(fields))
                    if a == b or key in seen:
                        raise ValueError(f"Self-pair or duplicate pair in {split}: {key}")
                    seen.add(key)
                    rows.append(dict(protein_a=a, protein_b=b, label=label, split=split))
        if len(rows) - before != expected:
            raise ValueError(f"{split} must contain {expected} pairs")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_csv(args.out, read_pairs(args.dataset_dir))


if __name__ == "__main__":
    main()
