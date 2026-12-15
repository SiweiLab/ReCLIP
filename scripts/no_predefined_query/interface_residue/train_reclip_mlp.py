"""Train the ReCLIP multilayer perceptron on partner-conditioned residue labels."""
import hashlib
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .fold_training import Direction, atomic_save, cli
    from .reclip_site_features import RepositoryReclipExtractor, feature_config, site_logits
else:
    from fold_training import Direction, atomic_save, cli
    from reclip_site_features import RepositoryReclipExtractor, feature_config, site_logits


class ResidueMLP(nn.Module):
    """ReCLIP DIPS head; layer names match the original fit checkpoints."""
    def __init__(self, bias):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(7680, 1024), nn.GELU(), nn.Dropout(0.2), nn.Linear(1024, 1)
        )
        with torch.no_grad():
            self.layers[-1].bias.fill_(bias)

    def forward(self, features):
        return self.layers(features).squeeze(-1)


class ReclipMLP:
    key = "reclip_mlp"
    head = staticmethod(ResidueMLP)

    def __init__(self, args):
        self.cache = args.cache / self.key
        self.protocol = feature_config()

    @staticmethod
    def arguments(parser):
        parser.add_argument("--reclip-repo", type=Path, help="Pinned ReCLIP checkout (feature preparation)")
        parser.add_argument("--mint-root", type=Path, help="Pinned MINT checkout with mint.ckpt (feature preparation)")

    def location(self, sample):
        sequence_pair = sample.focal_sequence + "\0" + sample.partner_sequence
        key = hashlib.sha256(sequence_pair.encode("ascii")).hexdigest()
        return self.cache / (key + ".pt"), key

    def prepare(self, rows, args, device):
        if args.mint_root is None or args.reclip_repo is None:
            raise ValueError("Feature preparation requires --mint-root and --reclip-repo")
        extractor = RepositoryReclipExtractor(
            device, args.esm_dir, args.mint_root, self.cache / "author", args.reclip_repo)
        for row in rows:
            for side in "ab":
                sample = Direction(row, side)
                path, key = self.location(sample)
                if not path.is_file():
                    payload = extractor.extract(sample)
                    atomic_save({"ordered_sequence_sha256": key, "payload": payload}, path)

    def logits(self, model, sample, device):
        path, key = self.location(sample)
        value = torch.load(path, map_location="cpu", weights_only=True)
        payload = value["payload"]
        cached_config = payload["feature_config"].copy()
        # Earlier caches also recorded file checksums alongside these settings.
        cached_config.pop("source_sha256", None)
        if (value["ordered_sequence_sha256"] != key or cached_config != self.protocol
                or payload["query_length"] != sample.focal_length):
            raise ValueError(f"Unexpected ReCLIP feature identity for {sample.pair_id}")
        return site_logits(model, payload, device)


if __name__ == "__main__":
    cli(ReclipMLP, __doc__)
