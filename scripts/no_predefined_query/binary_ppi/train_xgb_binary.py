"""Train on Intra1, select the binary readout on Intra0 and score Intra2."""

import argparse
import json
from pathlib import Path

import numpy as np

from ...common.metrics import RankedScores
from ...common.tables import area, read_csv, write_csv

CONFIG = Path(__file__).with_name("xgb_candidates.json")
SPLITS = {"Intra1": 163192, "Intra0": 59260, "Intra2": 52048}


def fit_candidate(features, labels, candidate, device):
    from xgboost import XGBClassifier

    params = dict(candidate["classifier_params"], device=device)
    estimator = XGBClassifier(**params)
    if candidate["sample_weight_policy"]["name"] == "balanced":
        weights = (len(labels) / (2 * np.bincount(labels, minlength=2)[labels])).astype(np.float32)
        estimator.fit(features, labels, sample_weight=weights, verbose=False)
    else:
        estimator.fit(features, labels, verbose=False)
    return estimator


def metrics(labels, scores, threshold):
    ranked = RankedScores(labels, scores)
    weights = np.ones(len(labels))
    n_positive = labels.sum()
    hits = scores >= threshold
    f1 = 2 * np.count_nonzero(hits & (labels == 1)) / (n_positive + hits.sum())
    return float(area(ranked.roc(weights))), ranked.average_precision(weights), float(f1)


def train(features, labels, indices, config, device):
    train_rows, validation_rows, test_rows = (indices[key] for key in SPLITS)
    results = []
    for candidate in config["candidates"]:
        estimator = fit_candidate(features[train_rows], labels[train_rows], candidate, device)
        validation_scores = estimator.predict_proba(features[validation_rows])[:, 1]
        auc, ap, f1 = metrics(labels[validation_rows], validation_scores, config["selection_threshold"])
        results.append(dict(candidate=candidate["name"], validation_auroc=auc, validation_auprc=ap,
                            validation_f1=f1))
    selected = min(results, key=lambda r: (-r["validation_auroc"], -r["validation_auprc"],
                                            -r["validation_f1"], r["candidate"]))["candidate"]
    candidate, = [c for c in config["candidates"] if c["name"] == selected]
    final_rows = np.r_[train_rows, validation_rows]
    fitted = fit_candidate(features[final_rows], labels[final_rows], candidate, device)
    test_scores = fitted.predict_proba(features[test_rows])[:, 1]
    return fitted, test_scores, selected, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="CSV with protein_a,protein_b,label,split")
    parser.add_argument("features", type=Path, help="NPY feature matrix in the same order as pairs")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    records = read_csv(args.pairs)
    features = np.load(args.features, mmap_mode="r", allow_pickle=False)
    if features.ndim != 2 or len(features) != len(records):
        parser.error("The feature matrix must have one row per pair")
    split = np.asarray([r["split"] for r in records])
    labels = np.asarray([int(r["label"]) for r in records])
    indices = {key: np.flatnonzero(split == key) for key in SPLITS}
    if set(split) != set(SPLITS) or {k:len(v) for k,v in indices.items()} != SPLITS:
        parser.error("Use the official Intra1, Intra0 and Intra2 split sizes")
    if any(set(labels[rows]) != {0, 1} for rows in indices.values()):
        parser.error("Each split must contain both binary labels")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    estimator, scores, selected, candidates = train(features, labels, indices, config, args.device)
    output = [dict(protein_a=records[i]["protein_a"], protein_b=records[i]["protein_b"],
                   label=labels[i], score=p) for i, p in zip(indices["Intra2"], scores)]
    write_csv(args.out_dir / "reclip_test_scores.csv", output)
    (args.out_dir / "validation_selection.json").write_text(
        json.dumps({"selected_candidate":selected,"validation_candidates":candidates}, indent=2)+"\n"
    )
    estimator.save_model(args.out_dir / "reclip_anchor.ubj")


if __name__ == "__main__":
    main()
