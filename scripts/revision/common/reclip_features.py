"""Feature extraction using the released ESM-2 and MINT implementations."""

import numpy as np

from .tables import read_csv


def top_five(context, attention):
    indices = np.argsort(-attention, axis=1)[:, :5]
    return pack_slots(context, indices)


def pack_slots(context, indices):
    slots = np.zeros((context.shape[0], 5, context.shape[2]), dtype=np.float32)
    slots[:, :indices.shape[1]] = context[np.arange(context.shape[0])[:, None], indices]
    return slots.ravel()


def pack_summary(context, indices):
    slots = np.zeros((context.shape[0], 5, context.shape[2]), dtype=np.float32)
    slots[:, 0] = context[:, indices].mean(axis=1, dtype=np.float32)
    return slots.ravel()


class ReCLIPEncoder:
    """Read the residue arrays used by the revision experiments."""

    def __init__(self, device):
        import torch
        from transformers import AutoTokenizer, EsmModel
        from scripts.four_classes_mutation.ReCLIP import common as pipeline

        self.torch = torch
        self.pipeline = pipeline
        self.pipeline.DEVICE = device
        self.device = device
        revision = "08e4846e537177426273712802403f7ba8261b6c"
        model_id = "facebook/esm2_t33_650M_UR50D"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.esm = EsmModel.from_pretrained(model_id, revision=revision, output_attentions=True).eval().to(device)
        self.mint, self.alphabet, self.mint_layers = pipeline.load_mint_model()
        self.layer_index = pipeline._norm_single_layer(32, self.esm.config.num_hidden_layers)

    def target(self, sequence):
        torch = self.torch
        encoded = self.tokenizer(sequence, return_tensors="pt", add_special_tokens=True)
        encoded = {name: item.to(self.device) for name, item in encoded.items()}
        if encoded["input_ids"].shape[1] != len(sequence) + 2:
            raise ValueError("Expected one token per residue plus the boundary tokens")
        with torch.no_grad():
            out = self.esm(**encoded, output_hidden_states=True, return_dict=True)
            hidden = out.hidden_states[self.layer_index]
            mask = self.esm.get_extended_attention_mask(encoded["attention_mask"],
                                                        encoded["input_ids"].shape, self.device)
            _, context, attention = self.pipeline.layer_head_value_context_and_attention(
                self.esm, hidden, mask, self.layer_index, use_attention_layernorm=True
            )
        residues = slice(1, len(sequence) + 1)
        return (context[0, :, residues].detach().cpu().float().numpy(),
                attention[0, :, residues, residues].detach().cpu().float().numpy(),
                hidden[0, residues].detach().cpu().float().numpy())

    def partner(self, target, partner, queries):
        torch = self.torch
        a = self.pipeline._encode_chain(target, self.alphabet)
        b = self.pipeline._encode_chain(partner, self.alphabet)
        if a.numel() + b.numel() > self.pipeline.MAX_MINT_TOKENS or len(partner) == 0:
            raise ValueError("Expected a nonempty partner within the MINT token budget")
        tokens = torch.cat((a, b))[None].to(self.device)
        chains = torch.cat((torch.zeros_like(a, dtype=torch.int32),
                            torch.ones_like(b, dtype=torch.int32)))[None].to(self.device)
        representation = self.pipeline._norm_single_layer(32, self.mint_layers) + 1
        with torch.no_grad():
            out = self.mint(tokens, chains, repr_layers=[representation], need_head_weights=True)
        residues = slice(len(a) + 1, len(a) + len(b) - 1)
        hidden = out["representations"][representation][0, residues].detach().cpu().float().numpy()
        attention = out["attentions"][0, self.mint_layers - 1]
        vectors = []
        for query in queries:
            if not 1 <= query <= len(target):
                raise ValueError("Query position is outside the original target window")
            weights = attention[:, query, residues].mean(dim=0)
            total = float(weights.sum())
            if np.isfinite(total) and total > 0:
                weights = weights / weights.sum()
            else:
                weights = torch.full_like(weights, 1 / len(partner))
            w = weights.detach().cpu().float().numpy()
            total = float(w.sum())
            normalized = w / total if np.isfinite(total) and total > 0 else np.full_like(w, 1 / len(w))
            vectors.append((hidden * normalized[:, None]).sum(axis=0))
        return np.asarray(vectors, dtype=np.float32), hidden


def aligned_mutation_rows(dataset, row_keys, pipeline):
    """Check that sequence inputs use the recorded order of mutation records."""
    frame = pipeline.load_dataset(dataset)
    manifest = read_csv(row_keys)
    if len(frame) != len(manifest):
        raise ValueError("Mutation input must match the bundled record manifest")
    for i, (raw, key) in enumerate(zip(frame.itertuples(index=False), manifest)):
        identity = (str(raw.Target_UPID), str(raw.Interactor_UPID), int(raw.Position),
                    str(raw.Before_AA), str(raw.After_AA), int(raw.Y2H_score))
        expected = (key["target_protein"], key["partner_protein"], int(key["position"]),
                    key["reference_aa"], key["alternate_aa"], int(key["label"]))
        if int(key["row_index"]) != i or identity != expected:
            raise ValueError(f"Mutation input differs from the record manifest at row {i}")
    return frame


def mutation_window(frame, index, pipeline):
    row = frame.iloc[index]
    return pipeline.truncate_pair_for_models(
        row[pipeline.MUT_SEQ_COL], row[pipeline.INTERACTOR_SEQ_COL], int(row[pipeline.POSITION_COL])
    )
