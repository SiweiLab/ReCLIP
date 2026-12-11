"""Set a signed query offset in a class I CSV for the existing ReCLIP pipeline."""

import argparse
from pathlib import Path

from ...common.tables import read_csv, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offset", required=True, type=int, choices=range(-2, 3))
    args = parser.parse_args()
    if args.dataset.resolve() == args.out.resolve():
        parser.error("Choose an output path different from the source CSV")
    rows = read_csv(args.dataset)
    for row in rows:
        length = len(row["Epitope"].strip())
        query = length // 2 + 1 + args.offset
        if not 1 <= query <= length:
            raise ValueError(f"Requested query lies outside peptide (length {length})")
        row["Pseudo_Position"] = query
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
