"""Read residue annotations, resolve intervals and write Figure 6 statistics."""

import csv
import gzip
import json


def records(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    for row in rows:
        if "p_value" in row:
            p = row["p_value"]
            row["p_bound"] = "<1e-200" if p == 0 else ""
            if p == 0:
                row["p_value"] = ""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def positions_in(intervals, lo, hi):
    return {p for a, b in intervals for p in range(max(a, lo), min(b, hi) + 1)}


