"""Generate one representation from the mutation ablation panel."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ...common.reclip_features import (ReCLIPEncoder, aligned_mutation_rows, mutation_window,
                                      pack_slots, pack_summary, top_five)
from ..folds import ROW_KEYS

METHODS = {"reclip": 7680, "intra_only": 6400, "inter_only": 1280, "pooled_esm2_mint": 2560,
           "queried_residue_only": 7680, "local_sequence_neighborhood": 7680,
           "random_neighborhood": 7680, "mint": 2560}


def random_slots(context, query, sample_key, seed):
    """Reproduce the recorded per-head sampling and insertion of the queried residue."""
    heads, length, _ = context.shape
    indices = []
    for head in range(heads):
        key = f"{seed}|{head}|{sample_key}"
        original = hashlib.sha256(key.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(original[:8], "little"))
        selected = rng.choice(length, min(5, length), replace=False)
        if query not in selected:
            anchored = hashlib.sha256((key + "|center_anchor_slot_v1").encode()).digest()
            slot = np.random.default_rng(int.from_bytes(anchored[:8], "little")).integers(len(selected))
            selected[slot] = query
        indices.append(selected)
    return pack_slots(context, np.asarray(indices))


def represent(encoder, target, partner, query, method, sample_key, seed):
    if method != "inter_only":
        context, attention, hidden = encoder.target(target)
    if method != "intra_only":
        vectors, partner_hidden = encoder.partner(target, partner, [query])
        if method == "inter_only":
            return vectors[0]
    if method == "pooled_esm2_mint":
        return np.concatenate((hidden.mean(axis=0), partner_hidden.mean(axis=0)))
    query0 = query - 1
    scores = attention[:, query0]
    if method == "queried_residue_only":
        target_vector = pack_summary(context, [query0])
    elif method == "local_sequence_neighborhood":
        size = len(np.unique(np.argsort(-scores, axis=1)[:, :5]))
        start = max(0, min(query0 - size // 2, len(target) - size))
        target_vector = pack_summary(context, np.arange(start, start + size))
    elif method == "random_neighborhood":
        target_vector = random_slots(context, query0, sample_key, seed)
    else:
        target_vector = top_five(context, scores)
    if method == "intra_only":
        return target_vector
    return np.concatenate((target_vector, vectors[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, choices=(13, 37, 71), default=13)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.method == "mint":
        import torch
        from scripts.four_classes_mutation.ReCLIP import common as mutation
        from scripts.four_classes_mutation.mint import mint_pair_embedding_prediction as mint

        mint.DEVICE = args.device
        frame = aligned_mutation_rows(args.dataset, ROW_KEYS, mutation)
        with torch.no_grad():
            matrix, _ = mint.build_features(frame, *mint.load_mint_model())
        with args.out.open("wb") as stream:
            np.save(stream, matrix, allow_pickle=False)
        return

    encoder = ReCLIPEncoder(args.device)
    frame = aligned_mutation_rows(args.dataset, ROW_KEYS, encoder.pipeline)
    matrix = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float32,
                                       shape=(len(frame), METHODS[args.method]))
    for i, row in enumerate(frame.itertuples(index=False)):
        target, partner, query = mutation_window(frame, i, encoder.pipeline)
        key = encoder.pipeline._make_sample_key(row)
        matrix[i] = represent(encoder, target, partner, query, args.method, key, args.seed)
    matrix.flush()


if __name__ == "__main__":
    main()
