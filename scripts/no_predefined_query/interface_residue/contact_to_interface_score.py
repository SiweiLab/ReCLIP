"""Convert interchain contact probabilities to one score per residue on each chain."""
import argparse
from pathlib import Path

import numpy as np


def interface_scores(matrix, length_a, length_b, *, full_matrix=False, transpose=False):
    """Return the A row maxima and B column maxima, in the record's chain order."""
    if length_a < 1 or length_b < 1:
        raise ValueError("Both chains must contain residues")
    matrix = np.asarray(matrix)
    if full_matrix:
        # The stored query may run in B,A order for a reverse-oriented record.
        split = length_b if transpose else length_a
        n = length_a + length_b
        if matrix.shape != (n, n):
            raise ValueError("Expected a full square matrix for the concatenated chains")
        matrix = matrix[:split, split:]
    if transpose:
        matrix = matrix.T
    if matrix.shape != (length_a, length_b):
        raise ValueError(f"Expected an interchain map of shape {(length_a, length_b)}, found {matrix.shape}")
    if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError("Expected finite contact probabilities between zero and one")
    return matrix.max(axis=1), matrix.max(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="Input .npy matrix or .npz archive")
    parser.add_argument("--key", help="Array name for .npz input, e.g. contact_probs")
    parser.add_argument("--length-a", type=int, required=True, help="Length of record chain A")
    parser.add_argument("--length-b", type=int, required=True, help="Length of record chain B")
    parser.add_argument("--full-matrix", action="store_true", help="Extract the upper-right block of a full Pairformer map")
    parser.add_argument("--transpose", action="store_true", help="The saved pair has the reverse chain order")
    parser.add_argument("--output", type=Path, required=True, help="New NPZ file containing scores_a and scores_b")
    args = parser.parse_args()
    if args.map.suffix == ".npz":
        if not args.key:
            parser.error(".npz input requires --key")
        with np.load(args.map, allow_pickle=False) as archive:
            matrix = archive[args.key]
    elif args.map.suffix == ".npy" and not args.key:
        matrix = np.load(args.map, allow_pickle=False)
    else:
        parser.error("Use .npy or .npz with --key")
    a, b = interface_scores(matrix, args.length_a, args.length_b,
                            full_matrix=args.full_matrix, transpose=args.transpose)
    with args.output.open("xb") as f:
        np.savez_compressed(f, scores_a=a, scores_b=b)


if __name__ == "__main__":
    main()
