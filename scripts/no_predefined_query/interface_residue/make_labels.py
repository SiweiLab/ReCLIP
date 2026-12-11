"""Recover partner-specific residue labels from the official DIPS-Plus v1.1 Pair files.

DIPS-Plus defines contacts by a heavy-atom distance strictly below
INTERFACE_CUTOFF_A. Its pos_idx entries are the DataFrame indices of the two
C-alpha rows representing a contacting residue pair. Residues appear in the
order of the released C-alpha rows; missing residues are not added.
"""
import argparse
import csv
import gzip
import random
from collections import namedtuple
from pathlib import Path

import numpy as np


INTERFACE_CUTOFF_A = 6
AMINO_ACIDS = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV",
))
Pair = namedtuple("Pair", "complex df0 df1 pos_idx neg_idx srcs id sequences", defaults=[{}])


def load_pair(path):
    import dill

    class ReleaseUnpickler(dill.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("atom3.pair", "Pair"):
                return Pair
            return super().find_class(module, name)

    with path.open("rb") as f:
        return ReleaseUnpickler(f).load()


def residue_labels(frame, positive_rows):
    if not frame.index.is_unique or len(frame[["pdb_name", "model", "chain"]].drop_duplicates()) != 1:
        raise ValueError("Expected unique atom-row indices from one model and chain")
    ca = frame.loc[frame.atom_name == "CA"]
    if ca.empty or ca.residue.duplicated().any():
        raise ValueError("Expected one C-alpha row per observed residue")
    sequence = "".join(AMINO_ACIDS[str(name).strip()] for name in ca.resname)
    if not np.all(np.isin(positive_rows, ca.index)):
        raise ValueError("A positive contact refers to an unknown C-alpha row")
    labels = "".join("1" if positive else "0" for positive in ca.index.isin(positive_rows))
    return sequence, labels


def make_record(path, pair):
    contacts = np.asarray(pair.pos_idx)
    if contacts.ndim != 2 or contacts.shape[1] != 2 or not len(contacts):
        raise ValueError("Expected a nonempty N-by-2 array of positive residue pairs")
    if not np.array_equal(contacts, contacts.astype(np.int64)):
        raise ValueError("Expected integer atom-row indices")
    row = {"pair_id": "dips_" + path.stem.replace(".", "_"),
           "pdb_id": path.name[:4].lower(), "complex": str(pair.complex)}
    for side, frame, positive in zip("ab", (pair.df0, pair.df1), contacts.T):
        sequence, labels = residue_labels(frame, positive)
        row[f"protein_{side}_id"] = f"{pair.complex}:model{frame.model.iloc[0]}:chain{frame.chain.iloc[0]}"
        row[f"length_{side}"] = len(sequence)
        row[f"sequence_{side}"] = sequence
        row[f"labels_{side}"] = labels
    return row


def verify_geometry(pair):
    """Check the released residue pairs against the experimental heavy-atom coordinates."""
    from scipy.spatial import cKDTree

    frames = [frame.loc[frame.element != "H"] for frame in (pair.df0, pair.df1)]
    xyz = [frame[["x", "y", "z"]].to_numpy(dtype=float) for frame in frames]
    residue_ids = [frame.residue.to_numpy() for frame in frames]
    neighbors = cKDTree(xyz[0]).query_ball_tree(cKDTree(xyz[1]), r=INTERFACE_CUTOFF_A)
    observed = {(residue_ids[0][i], residue_ids[1][j])
                for i, js in enumerate(neighbors) for j in js
                if np.linalg.norm(xyz[0][i] - xyz[1][j]) < INTERFACE_CUTOFF_A}
    left, right = np.asarray(pair.pos_idx).T
    expected = set(zip(pair.df0.loc[left, "residue"], pair.df1.loc[right, "residue"]))
    if observed != expected:
        raise ValueError("Released residue pairs disagree with the experimental heavy-atom contacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="One trusted DIPS-Plus .dill file or the extracted release directory")
    parser.add_argument("--output", type=Path, required=True, help="New CSV or CSV.GZ file")
    parser.add_argument("--assign-folds", action="store_true",
                        help="Rebuild random_ppi_10fold for the complete 38,400-record release")
    parser.add_argument("--verify-geometry", action="store_true",
                        help="Also check pos_idx against the experimental coordinates (requires SciPy)")
    args = parser.parse_args()
    paths = list(args.source.rglob("*.dill")) if args.source.is_dir() else [args.source]
    if not paths or any(p.suffix != ".dill" or not p.is_file() for p in paths):
        parser.error("No DIPS-Plus .dill files found")
    paths_by_id = {"dips_" + path.stem.replace(".", "_"): path for path in paths}
    if len(paths_by_id) != len(paths):
        parser.error("Duplicate DIPS-Plus record ID")
    ids = sorted(paths_by_id)
    fields = ["pair_id", "pdb_id", "complex", "protein_a_id", "protein_b_id", "length_a", "length_b",
              "sequence_a", "sequence_b", "labels_a", "labels_b"]
    if args.assign_folds:
        if len(ids) != 38400:
            parser.error("--assign-folds requires the complete 38,400-record release")
        shuffled = ids.copy()
        random.Random(42).shuffle(shuffled)
        folds = {pair_id: index % 10 for index, pair_id in enumerate(shuffled)}
        fields.append("random_ppi_10fold")
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "xt", newline="") as f:
        try:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for pair_id in ids:
                path = paths_by_id[pair_id]
                pair = load_pair(path)
                row = make_record(path, pair)
                if args.verify_geometry:
                    verify_geometry(pair)
                if args.assign_folds:
                    row["random_ppi_10fold"] = folds[pair_id]
                writer.writerow(row)
        except BaseException:
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
