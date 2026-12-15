"""Build a row index for the shared peptide–MHC test set."""

import argparse
import csv
import gzip
from pathlib import Path

# Keep the allele order used to assign the bootstrap seeds.
ALLELES = ("HLA-A02:02", "HLA-A32:01", "HLA-B38:01",
           "HLA-B40:02", "HLA-C03:03", "HLA-C05:01")


def test_rows(directory):
    for allele in ALLELES:
        path = directory / f"ClassI_crossval_{allele}_210.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row_id, row in enumerate(csv.DictReader(stream)):
                if row["Set"] == "Test":
                    if row["MHC"] != allele or row["Hit"] not in ("0", "1"):
                        raise ValueError(f"Unexpected test record in {path} at row {row_id}")
                    yield allele, row_id, int(row["Hit"]), row["Epitope"]


def training_overlap(peptides, directory):
    """Match by peptide sequence across all alleles in all ten partitions."""
    seen = set()
    for fold in range(5):
        for kind in ("ba", "el"):
            path = directory / f"c{fold:03d}_{kind}"
            with path.open() as stream:
                for line in stream:
                    peptide, _, _ = line.split()
                    if peptide in peptides:
                        seen.add(peptide)
    return seen


def make_index(records, directory):
    rows = list(records)
    seen = training_overlap({row[3] for row in rows}, directory)
    for allele, row_id, label, peptide in rows:
        yield (allele, row_id, label, int(peptide not in seen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("class_i", type=Path)
    parser.add_argument("partitions", type=Path)
    parser.add_argument("out", type=Path, help="Output .csv or .csv.gz")
    args = parser.parse_args()
    rows = list(make_index(test_rows(args.class_i), args.partitions))
    if len(rows) != 80886 or sum(r[3] for r in rows) != 70372:
        raise ValueError("Unexpected cohort size. Check the class I files and BA/EL partitions.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if args.out.suffix == ".gz" else open
    with opener(args.out, "wt", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("allele", "row_id", "label", "retained"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
