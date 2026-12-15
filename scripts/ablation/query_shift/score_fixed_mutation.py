"""Score shifted mutation features with the existing center-query fold models."""

import argparse
from pathlib import Path

import numpy as np

from .evaluate_mutation import ELIGIBLE_ROWS, METHODS
from ...common.tables import read_csv, write_csv
from ..folds import ROW_KEYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row_ids", type=Path, help="CSV with row_index in feature matrix order")
    parser.add_argument("features", type=Path, help="Folder containing one NPY matrix per shift")
    parser.add_argument("models", type=Path, help="Folder containing fold_0.ubj through fold_9.ubj")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    from xgboost import Booster, DMatrix

    manifest = {int(r["row_index"]): r for r in read_csv(ROW_KEYS)}
    ids = np.asarray([int(r["row_index"]) for r in read_csv(args.row_ids)])
    eligible = [int(r["row_index"]) for r in read_csv(ELIGIBLE_ROWS)]
    if np.sort(ids).tolist() != eligible:
        parser.error("Use the recorded 55,417 distinct IDs eligible for every shift")
    folds = np.asarray([int(manifest[i]["mutation_random_10fold"]) for i in ids])
    labels = [int(manifest[i]["label"]) for i in ids]
    models = {}
    for fold in range(10):
        model = Booster(params={"device": "cpu"})
        model.load_model(args.models / f"fold_{fold}.ubj")
        models[fold] = model
    output = []
    for method in METHODS:
        features = np.load(args.features / f"{method}.npy", mmap_mode="r", allow_pickle=False)
        if features.ndim != 2 or len(features) != len(ids):
            raise ValueError(f"{method} has the wrong feature shape")
        probability = np.empty((len(ids), 4), dtype=float)
        for fold, model in models.items():
            rows = np.flatnonzero(folds == fold)
            probability[rows] = model.predict(DMatrix(features[rows]))
        for i, scores in enumerate(probability):
            output.append(dict(row_id=ids[i], fold=folds[i], label=labels[i], method=method,
                               **{f"p{k}": v for k, v in enumerate(scores)}))
    write_csv(args.out, output)


if __name__ == "__main__":
    main()
