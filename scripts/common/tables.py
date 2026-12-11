"""CSV and ROC inputs shared by the evaluation scripts."""

import csv
import gzip
from collections import defaultdict

import numpy as np


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty result table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_curves(path):
    coords = defaultdict(list)
    for row in read_csv(path):
        coords[row["method"]].append(
            (float(row["false_positive_rate"]), float(row["true_positive_rate"]))
        )
    return {name: np.asarray(points) for name, points in coords.items()}


def area(points):
    """Trapezoidal area with support for NumPy 1.x and 2.x."""
    x, y = points.T
    return float(np.dot(np.diff(x), (y[1:] + y[:-1]) / 2))
