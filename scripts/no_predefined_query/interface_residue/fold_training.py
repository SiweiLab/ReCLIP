"""Train one held-out fold using the DIPS-Plus neural-head protocol."""
import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F


SEED = 42
RESIDUES_PER_STEP = 512
MAX_EPOCHS = 50
PATIENCE = 10
DEFAULT_RECORDS = Path(__file__).resolve().parents[3] / "data/no_predefined_query/interface_residue/records.csv.gz"


@dataclass(frozen=True)
class Direction:
    record: dict
    side: str

    @property
    def focal_sequence(self):
        return self.record["sequence_" + self.side]

    @property
    def partner_sequence(self):
        return self.record["sequence_" + ("b" if self.side == "a" else "a")]

    @property
    def focal_length(self):
        return len(self.focal_sequence)

    @property
    def pair_id(self):
        return self.record["pair_id"] + "__focal_" + self.side.upper()

    @property
    def labels(self):
        return self.record["labels_" + self.side]

    def target(self, device):
        labels = np.frombuffer(self.labels.encode("ascii"), dtype=np.uint8) - ord("0")
        return torch.tensor(labels, dtype=torch.float32, device=device)


def load_records(path):
    with gzip.open(path, "rt", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["pair_id"])
    ids = [row["pair_id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Expected unique DIPS-Plus record identifiers")
    for row in rows:
        if not 0 <= int(row["random_ppi_10fold"]) < 10:
            raise ValueError(f"Invalid test fold for {row['pair_id']}")
        for side in "ab":
            seq, labels = row["sequence_" + side], row["labels_" + side]
            if len(seq) != len(labels) or not set(labels) <= {"0", "1"} or "1" not in labels:
                raise ValueError(f"Invalid residue labels for {row['pair_id']} chain {side}")
    return rows


def partitions(rows, fold):
    subsets = {"train": [], "val": [], "test": []}
    for row in rows:
        owner = int(row["random_ppi_10fold"])
        task = "test" if owner == fold else "val" if owner == (fold + 1) % 10 else "train"
        subsets[task].extend(Direction(row, side) for side in "ab")
    if any(not subset for subset in subsets.values()):
        raise ValueError("An empty fold partition cannot be trained or evaluated")
    return subsets


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(obj, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_sha(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            digest.update(data)
    if digest.hexdigest() != expected:
        raise ValueError(f"File differs from the benchmark version: {path}")


def verify_esm(directory):
    if directory is None:
        raise ValueError("Supply the local ESM-2 snapshot with --esm-dir")
    expected = {
        "model.safetensors": "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
        "config.json": "539095c22efc52a09d6147074ba4ca119f76a890df5901213b2b55f7d2f96b2b",
        "tokenizer_config.json": "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
        "special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
        "vocab.txt": "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
    }
    for name, digest in expected.items():
        verify_sha(directory / name, digest)


def configure(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; specify --device cpu for a CPU replay")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def predict(fit, model, sample, device):
    logits = fit.logits(model, sample, device)
    if logits.shape != (sample.focal_length,) or not torch.isfinite(logits).all():
        raise ValueError(f"Invalid logits for {sample.pair_id}")
    return logits


@torch.no_grad()
def validation_bce(fit, model, samples, device):
    model.eval()
    total_loss = 0.0
    for sample in samples:
        logits = predict(fit, model, sample, device)
        total_loss += F.binary_cross_entropy_with_logits(
            logits, sample.target(device), reduction="sum").item()
    return total_loss / sum(sample.focal_length for sample in samples)


def score_test(fit, model, samples, device, path, fold):
    model.eval()
    scores = {"a": [], "b": []}
    ids = []
    with torch.no_grad():
        for sample in samples:
            if sample.side == "a":
                ids.append(sample.record["pair_id"])
            scores[sample.side].append(torch.sigmoid(predict(fit, model, sample, device)).cpu().numpy())
    arrays = {"pair_ids": np.array(ids), "method": np.array(fit.key), "test_fold": np.array(fold)}
    for side, vectors in scores.items():
        arrays["scores_" + side] = np.concatenate(vectors).astype(np.float32, copy=False)
        arrays["offsets_" + side] = np.cumsum([0] + [len(v) for v in vectors], dtype=np.int64)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(fit, subsets, fold, out, device):
    out.mkdir(parents=True, exist_ok=False)
    configure(device)
    positives = sum(sample.labels.count("1") for sample in subsets["train"])
    residues = sum(sample.focal_length for sample in subsets["train"])
    bias = math.log(positives / (residues - positives))
    model = fit.head(bias).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best, stale = math.inf, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = list(range(len(subsets["train"])))
        random.Random(SEED + epoch).shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0
        for position, index in enumerate(order):
            sample = subsets["train"][index]
            logits = predict(fit, model, sample, device)
            loss = F.binary_cross_entropy_with_logits(logits, sample.target(device), reduction="sum")
            loss.backward()
            accumulated += sample.focal_length
            if accumulated >= RESIDUES_PER_STEP or position == len(order) - 1:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all():
                            raise ValueError("Nonfinite parameter gradient")
                        parameter.grad.mul_(1.0 / accumulated)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
        value = validation_bce(fit, model, subsets["val"], device)
        print(f"Epoch {epoch}: validation BCE {value:.7f}", flush=True)
        if value < best:
            best, stale = value, 0
            atomic_save({"head": model.state_dict(), "epoch": epoch, "val_bce": best,
                         "method": fit.key, "test_fold": fold}, out / "best.pt")
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    state = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["head"])
    score_test(fit, model, subsets["test"], device, out / "test_scores.npz", fold)


def cli(method, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--cache", type=Path, required=True, help="Directory for frozen inputs")
    parser.add_argument("--prepare-features", action="store_true", help="Cache frozen inputs for all records")
    parser.add_argument("--esm-dir", type=Path, help="Pinned ESM-2 Hugging Face snapshot (feature preparation)")
    parser.add_argument("--fold", type=int, choices=range(10), help="Held-out fold")
    parser.add_argument("--out", type=Path, help="New output directory for a single fold")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    method.arguments(parser)
    args = parser.parse_args()
    if args.prepare_features and (args.fold is not None or args.out is not None):
        parser.error("--prepare-features is separate from training a fold")
    if not args.prepare_features and (args.fold is None or args.out is None):
        parser.error("training requires both --fold and --out")
    rows = load_records(args.records)
    device = torch.device(args.device)
    configure(device)
    fit = method(args)
    if args.prepare_features:
        fit.prepare(rows, args, device)
    else:
        train(fit, partitions(rows, args.fold), args.fold, args.out, device)
