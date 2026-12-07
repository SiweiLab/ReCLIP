"""Fit the published SPPIDER-seq interaction model on frozen ESM-2 embeddings."""
import hashlib
import importlib.util
from pathlib import Path

import torch

if __package__:
    from .fold_training import atomic_save, cli, verify_esm, verify_sha
else:
    from fold_training import atomic_save, cli, verify_esm, verify_sha


class SppiderSeq:
    key = "sppider_seq"

    def __init__(self, args):
        self.cache = args.cache / self.key
        path = args.sppider_cli
        verify_sha(path, "f869b1c869777a9d5510da645d576c4043c4e1bf4c099318ecc83747cac9749c")
        spec = importlib.util.spec_from_file_location("sppider_release", path)
        self.author = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.author)
        if self.author.IMPORT_ERROR is not None:
            raise RuntimeError("Install the SPPIDER-seq CLI dependencies") from self.author.IMPORT_ERROR

    @staticmethod
    def arguments(parser):
        parser.add_argument("--sppider-cli", type=Path, required=True,
                            help="cli/sppider_seq.py from the v2.0-manuscript release")

    def head(self, bias):
        return self.author.ChunkwiseInteractionModel(embed_dim=1280, num_heads=16, initial_bias=bias)

    def location(self, sequence):
        key = hashlib.sha256(sequence.encode("ascii")).hexdigest()
        return self.cache / (key + ".pt"), key

    @torch.no_grad()
    def prepare(self, rows, args, device):
        verify_esm(args.esm_dir)
        self.author.device = device
        self.author.tokenizer = self.author.EsmTokenizer.from_pretrained(args.esm_dir)
        encoder = self.author.EsmModel.from_pretrained(args.esm_dir)
        self.author.esm_model = encoder.to(device).eval().requires_grad_(False)
        for row in rows:
            for side in "ab":
                sequence = row["sequence_" + side]
                path, key = self.location(sequence)
                if not path.is_file():
                    chunks, length = self.author.embed_sequence_chunks(sequence)
                    if length != len(sequence):
                        raise ValueError(f"Incomplete SPPIDER-seq embedding for {row['pair_id']}")
                    atomic_save({"sequence_sha256": key, "chunks": chunks}, path)

    def chunks(self, sequence):
        path, key = self.location(sequence)
        value = torch.load(path, map_location="cpu", weights_only=True)
        if value["sequence_sha256"] != key:
            raise ValueError(f"SPPIDER-seq embedding identity mismatch: {path}")
        return value["chunks"]

    def logits(self, model, sample, device):
        query = self.chunks(sample.focal_sequence)
        context = self.chunks(sample.partner_sequence)
        parts = model([c["embedding"].to(device) for c in query],
                      [c["embedding"].to(device) for c in context])
        return self.author.merge_chunk_logits_to_full(
            parts, [c["start_idx"] for c in query], sample.focal_length, device)


if __name__ == "__main__":
    cli(SppiderSeq, __doc__)
