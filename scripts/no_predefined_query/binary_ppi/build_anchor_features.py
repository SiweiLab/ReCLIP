"""Build symmetric ReCLIP-Anchor features for the binary PPI experiment."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from ...common.reclip_features import ReCLIPEncoder, top_five
from ...common.tables import read_csv

WINDOW = 510
STRIDE = 255


def incoming_scores(attention):
    attention = np.asarray(attention, dtype=np.float64)
    if attention.ndim != 3 or attention.shape[1] != attention.shape[2]:
        raise ValueError("Expected residue attention in (head, query, residue) order")
    incoming = attention.mean(axis=(0, 1))
    mean = incoming.mean()
    if not np.isfinite(incoming).all() or mean <= 0:
        raise ValueError("Expected finite incoming attention with positive mean")
    return incoming / mean


def windows(length):
    if length < 1:
        raise ValueError("Protein sequences must be nonempty")
    tail = max(0, length - WINDOW)
    starts = list(range(0, tail + 1, STRIDE))
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def select_anchors(sequence, encoder):
    sums = np.zeros(len(sequence), dtype=np.float64)
    counts = np.zeros(len(sequence), dtype=np.int64)
    short_payload = None
    for start in windows(len(sequence)):
        window = sequence[start:start + WINDOW]
        context, attention, _ = encoder.target(window)
        scores = incoming_scores(attention)
        sums[start:start + len(window)] += scores
        counts[start:start + len(window)] += 1
        if len(sequence) <= WINDOW:
            short_payload = context, attention
    scores = sums / counts
    anchors = np.argsort(-scores, kind="stable")[:3]
    selected = scores[anchors]
    weights = selected / sum(selected)
    return anchors, weights, short_payload


def weighted_pool(vectors, weights):
    matrix = np.asarray(vectors, dtype=np.float32)
    return np.sum(matrix.astype(np.float64) * np.asarray(weights)[:, None], axis=0).astype(np.float32)


def read_fasta(path):
    sequences = {}
    name = None
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in sequences:
                    raise ValueError(f"Duplicate FASTA record: {name}")
                sequences[name] = []
            else:
                if name is None:
                    raise ValueError("FASTA sequence precedes the first header")
                sequences[name].append(line)
    return {name: "".join(parts).upper() for name, parts in sequences.items()}


def build(pairs, sequences, encoder, out):
    @lru_cache(maxsize=None)
    def target_features(protein):
        sequence = sequences[protein]
        anchors, weights, short_payload = select_anchors(sequence, encoder)
        windows_by_anchor = [encoder.pipeline._extract_center_window(sequence, int(a), WINDOW)
                             for a in anchors]
        payloads = {} if short_payload is None else {sequence: short_payload}
        vectors = []
        for sequence_window, index in windows_by_anchor:
            if sequence_window not in payloads:
                context, attention, _ = encoder.target(sequence_window)
                payloads[sequence_window] = (context, attention)
            context, attention = payloads[sequence_window]
            vectors.append(top_five(context, attention[:, index]))
        return anchors, weights, weighted_pool(vectors, weights)

    def directed(a, b):
        anchors, weights, _ = target_features(a)
        groups = defaultdict(list)
        for i, anchor in enumerate(anchors):
            target, partner, query = encoder.pipeline.truncate_pair_for_models(
                sequences[a], sequences[b], int(anchor) + 1
            )
            groups[target, partner].append((i, query))
        features = [None] * len(anchors)
        for (target, partner), items in groups.items():
            vectors, _ = encoder.partner(target, partner, [q for _, q in items])
            for (i, _), vector in zip(items, vectors):
                features[i] = vector
        return weighted_pool(features, weights)

    out.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(out, mode="w+", shape=(len(pairs), 7680), dtype=np.float32)
    for i, pair in enumerate(pairs):
        a, b = pair["protein_a"], pair["protein_b"]
        target = (target_features(a)[2] + target_features(b)[2]) * np.float32(0.5)
        partner = (directed(a, b) + directed(b, a)) * np.float32(0.5)
        matrix[i] = np.concatenate((target, partner))
    matrix.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Pair CSV from the fixed benchmark splits")
    parser.add_argument("fasta", type=Path, help="Accession-keyed FASTA from the benchmark")
    parser.add_argument("out", type=Path, help="Output NPY matrix")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    build(read_csv(args.pairs), read_fasta(args.fasta), ReCLIPEncoder(args.device), args.out)


if __name__ == "__main__":
    main()
