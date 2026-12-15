"""Fit a matched multiclass XGBoost readout on explicit mutation folds."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..common.tables import read_csv, write_csv
from .folds import PROTOCOLS, ROW_KEYS, read_folds

PARAMETERS = Path(__file__).resolve().parents[1] / "common" / "xgb_params.json"


def fit(features, labels, folds, method, params, model_dir=None):
    from xgboost import XGBClassifier

    scores = []
    for fold, indices in folds.items():
        matrix = (np.load(features / f"fold_{fold}.npy", mmap_mode="r", allow_pickle=False)
                  if isinstance(features, Path) else features)
        if matrix.ndim != 2 or len(matrix) != len(labels):
            raise ValueError("Feature matrices must follow the canonical mutation row manifest")
        train, test = indices["train"], indices["test"]
        if np.intersect1d(train, test).size:
            raise ValueError(f"Fold {fold} contains overlapping training and test rows")
        if set(labels[train]) != {0, 1, 2, 3}:
            raise ValueError(f"Training fold {fold} must contain all four classes")
        estimator = XGBClassifier(**params)
        estimator.fit(matrix[train], labels[train])
        probability = estimator.predict_proba(matrix[test])
        for row, p in zip(test, probability):
            scores.append(dict(row_id=row, fold=fold, label=labels[row], method=method,
                               **{f"p{i}": v for i, v in enumerate(p)}))
        if model_dir is not None:
            model_dir.mkdir(parents=True, exist_ok=True)
            estimator.save_model(model_dir / f"fold_{fold}.ubj")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path,
                        help="Canonical NPY feature matrix or a directory of fold_N.npy matrices")
    parser.add_argument("out", type=Path)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--method", required=True, help="Method key assigned to predictions")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model-dir", type=Path, help="Optional folder for fitted fold models")
    args = parser.parse_args()
    params = json.loads(PARAMETERS.read_text(encoding="utf-8"))
    params.update(
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        n_jobs=4,
        tree_method="hist",
        base_score=0.5,
        device=args.device,
    )
    labels = np.asarray([int(r["label"]) for r in read_csv(ROW_KEYS)])
    features = (args.features if args.features.is_dir() else
                np.load(args.features, mmap_mode="r", allow_pickle=False))
    write_csv(args.out, fit(features, labels, read_folds(args.protocol),
                            args.method, params, args.model_dir))


if __name__ == "__main__":
    main()
