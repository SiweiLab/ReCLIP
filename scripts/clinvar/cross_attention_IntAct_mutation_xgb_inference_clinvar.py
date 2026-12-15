#!/usr/bin/env python3
"""Score ClinVar interactions with the released four-class mutation head."""

import argparse
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


MUTATION_DIR = Path(__file__).resolve().parents[1] / "four_classes_mutation" / "ReCLIP"
MODEL_SHA256 = "8744392e55c067903ffefcb5fd0862a7b1f971043f211b8f26bb8c87f89cbb16"
FEATURE_DIM = 7680
SEQUENCE_COLUMNS = ("Mutated_Seq", "Mutated_Seq_unless_WT", "Mutated_Seq (unless WT)")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="ClinVar interaction TSV or CSV")
    parser.add_argument("--model", type=Path, required=True, help="Trusted mutation XGBClassifier pickle")
    parser.add_argument("--model-sha256", default=MODEL_SHA256,
                        help="Expected SHA-256 of the pickle (defaults to the released fold 5 head)")
    parser.add_argument("--output", type=Path, required=True, help="Scored table")
    parser.add_argument("--sep", default="\t", help="Input and output delimiter (default: tab)")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild the ClinVar feature matrix")
    parser.add_argument("--chunk-size", type=int, default=0, help="Also write parts of this many rows")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Device for ESM-2 and MINT")
    args = parser.parse_args()
    if args.sep == r"\t":
        args.sep = "\t"
    if len(args.sep) != 1 or args.chunk_size < 0:
        parser.error("Use a single delimiter and a nonnegative chunk size")
    return args


def load_classifier(path, expected_sha256):
    import xgboost as xgb

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256.lower():
        raise ValueError("Model SHA-256 mismatch. Check the mutation .pkl file and its source.")
    clf = pickle.loads(data)
    if not isinstance(clf, xgb.XGBClassifier) or clf.n_features_in_ != FEATURE_DIM:
        raise ValueError(f"Expected a mutation XGBClassifier with {FEATURE_DIM} features")
    if not np.array_equal(clf.classes_, np.arange(4)) or clf.objective != "multi:softprob":
        raise ValueError("Expected a four-class multi:softprob model with classes 0 to 3")
    # The exported XGBoost 1.6.2 head records the training GPU as its predictor.
    clf.set_params(predictor="cpu_predictor", gpu_id=-1)
    return clf


def read_interactions(path, sep):
    df = pd.read_csv(path, sep=sep, dtype=str, low_memory=False)
    seq_col = next((name for name in SEQUENCE_COLUMNS if name in df), None)
    if seq_col is None:
        raise ValueError("Missing mutated sequence column (Mutated_Seq)")
    required = [seq_col, "Position", "Interactor_Seq"]
    missing = [name for name in required if name not in df]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    valid = df.dropna(subset=required).reset_index(drop=True)
    if len(valid) != len(df):
        print(f"Dropped {len(df) - len(valid)} rows with missing sequences or positions")
    if valid.empty:
        raise ValueError("No complete interactions in the input")
    valid["Position"] = valid["Position"].astype(int)
    if not valid["Position"].between(1, valid[seq_col].str.len()).all():
        raise ValueError("Position must be a one-based index in the mutated sequence")
    return valid, seq_col


def build_features(df, seq_col, device, force_rebuild):
    # Import the same feature builder used for the four-class IntAct experiments.
    sys.path.insert(0, str(MUTATION_DIR))
    import run_reclip_prediction_save as mutation

    common = mutation.common_module
    if device != "auto":
        common.DEVICE = device
    rows = df[[seq_col, "Position", "Interactor_Seq"]].copy()
    rows.columns = [common.MUT_SEQ_COL, common.POSITION_COL, common.INTERACTOR_SEQ_COL]
    # Different partners can share a mutation ID. Include both sequences and row order.
    digest = hashlib.sha256()
    for target, position, partner in rows.itertuples(index=False, name=None):
        digest.update(f"{target}\0{position}\0{partner}\n".encode())
    prefix = f"clinvar_{mutation.artifact_prefix(mutation.ESM_LAYER, common.K_SEQ)}_{digest.hexdigest()}"

    tokenizer, esm, layer, _ = common.load_hf_esm2(mutation.ESM_LAYER)
    mint, alphabet, layers = common.load_mint_model()
    features, _, _, dims = mutation.build_feature_matrix(
        df_all=rows, hf_tok=tokenizer, hf_model=esm, select_layer_idx=layer,
        mint_model=mint, mint_alphabet=alphabet,
        mint_attn_layer_idx=common._norm_single_layer(mutation.MINT_ATTN_LAYER, layers),
        partner_mint_layer_idx=common._norm_single_layer(mutation.PARTNER_MINT_LAYER, layers),
        top_k=common.K_SEQ, prefix=prefix, force_rebuild=force_rebuild,
    )
    if (dims["target_feature_dim"], dims["partner_feature_dim"]) != (6400, 1280):
        raise ValueError(f"Unexpected mutation feature layout: {dims}")
    return features


def main():
    args = parse_args()
    df, seq_col = read_interactions(args.input, args.sep)
    clf = load_classifier(args.model, args.model_sha256)
    features = build_features(df, seq_col, args.device, args.force_rebuild)
    probabilities = clf.predict_proba(features)
    if (probabilities.shape != (len(df), 4) or not np.isfinite(probabilities).all()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Expected four normalized class probabilities per interaction")
    df["pred_class"] = probabilities.argmax(axis=1)
    for idx in range(4):
        df[f"proba_{idx}"] = probabilities[:, idx]

    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.chunk_size:
        for i, start in enumerate(range(0, len(df), args.chunk_size)):
            part = path.with_name(f"{path.stem}_part{i}{path.suffix}")
            df.iloc[start:start + args.chunk_size].to_csv(part, sep=args.sep, index=False)
    df.to_csv(path, sep=args.sep, index=False)
    print(f"Wrote {len(df)} scored interactions to {path}")


if __name__ == "__main__":
    main()
