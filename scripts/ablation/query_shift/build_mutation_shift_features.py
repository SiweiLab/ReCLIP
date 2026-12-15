"""Build ReCLIP features for the recorded mutation rows at each query offset."""

import argparse
from pathlib import Path

import numpy as np

from .evaluate_mutation import ELIGIBLE_ROWS, METHODS, OFFSETS
from ...common.reclip_features import ReCLIPEncoder, aligned_mutation_rows, mutation_window, top_five
from ...common.tables import read_csv
from ..folds import ROW_KEYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Original IntAct task TSV")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    encoder = ReCLIPEncoder(args.device)
    frame = aligned_mutation_rows(args.dataset, ROW_KEYS, encoder.pipeline)
    ids = [int(r["row_index"]) for r in read_csv(ELIGIBLE_ROWS)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    matrices = [np.lib.format.open_memmap(args.out_dir / f"{shift}.npy", mode="w+",
                                         dtype=np.float32, shape=(len(ids), 7680))
                for shift in METHODS]
    for i, row_id in enumerate(ids):
        target, partner, center = mutation_window(frame, row_id, encoder.pipeline)
        queries = [center + offset for offset in OFFSETS]
        if queries[0] < 1 or queries[-1] > len(target):
            raise ValueError(f"Row {row_id} cannot support all recorded shifts")
        context, attention, _ = encoder.target(target)
        partner_vectors, _ = encoder.partner(target, partner, queries)
        for matrix, query, partner_vector in zip(matrices, queries, partner_vectors):
            matrix[i] = np.concatenate((top_five(context, attention[:, query - 1]), partner_vector))
    for matrix in matrices:
        matrix.flush()


if __name__ == "__main__":
    main()
