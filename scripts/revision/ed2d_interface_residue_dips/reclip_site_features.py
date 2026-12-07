"""DIPS residue adapter calling pinned, unmodified released ReCLIP functions.

The released PTM/site entry point is used because the interface task supplies a
site, not a hypothetical mutation. One row per focal residue is the only input
adaptation. Cropping, ESM features, ranking and partner pooling belong to the
author code. No sliding-window ensemble or maximum-logit reduction is used.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

COMMIT = 'd24369dc3a8a206de8b9f1b028f2e262581731f6'
PROTOCOL = 'released_reclip_ptm_site_features_v1'
SOURCE_PATHS = {
    'common.py': 'scripts/four_classes_mutation/ReCLIP/common.py',
    'ptm_support.py': 'scripts/ptm/ReCLIP/ptm_reclip_support.py',
    'ptm_entry.py': 'scripts/ptm/ReCLIP/esm2_ptm_reclip_prediction_save.py',
}
PINS = {
    'common.py': '9de1156588d3237a7489c5ddcf27eb3a280dc927504d49865674c6904f660ff1',
    'ptm_entry.py': '7ea02442417655164acf6a0f265a62bf27a085654785c2c0d9e75df9a202c575',
    'ptm_support.py': 'afd0b4b49744a7606bee1bff525ea7f63f75800e1f349ad17d4a20a0846b1256',
}


def source_files(source_dir):
    paths = []
    for name, expected in PINS.items():
        path = Path(source_dir) / SOURCE_PATHS[name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Released ReCLIP source changed: ' + str(path))
        paths.append(path)
    return paths


def feature_config():
    return dict(protocol=PROTOCOL, repository_commit=COMMIT,
        hf_model='facebook/esm2_t33_650M_UR50D', hf_layer=32,
        mint_attention_layer=32, mint_representation_layer=32,
        top_k=5, target_feature_space='context', use_attention_layernorm=True,
        target_selection='author_numpy_argsort', target_max_residues=510,
        pair_max_residues=1020, cropping='author_site_center_and_partner_prefix',
        logit_pooling='none_one_feature_per_site', source_sha256=PINS.copy())


def _definitions(path, names, namespace):
    """Compile the exact author definitions without invoking task CLI/imports.

    No AST node is rewritten. This avoids unrelated XGBoost/ten-fold setup and
    import-time RNG changes. Function globals are supplied explicitly below.
    Full source files, not extracted/reimplemented snippets, are checksum-pinned.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = []
    found = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            keys = {node.name}
        elif isinstance(node, ast.Assign):
            keys = {t.id for t in node.targets if isinstance(t, ast.Name)}
        else:
            continue
        if keys & names:
            selected.append(node)
            found.update(keys & names)
    if found != names:
        raise ValueError('Missing released definitions: ' + repr(names - found))
    prefix = ast.parse('from __future__ import annotations').body
    exec(compile(ast.Module(body=prefix + selected, type_ignores=[]), str(path), 'exec'), namespace)
    return SimpleNamespace(**namespace)


def author_api(cache_root, device, source_dir):
    source_files(source_dir)
    shared = dict(np=np, pd=pd, torch=torch, Path=Path, os=os, sys=sys,
                  tempfile=tempfile, OrderedDict=OrderedDict, tqdm=tqdm, cp=None)
    common_names = {
        'HF_MODEL_ID', 'K_SEQ', 'MAX_HF_TOKENS', 'MAX_MINT_TOKENS',
        'MAX_MUT_RESIDUES', 'MAX_TOTAL_RESIDUES', '_norm_single_layer',
        'load_hf_esm2', 'load_mint_model', '_encode_chain', 'hash_key', '_release_gpu_memory',
        '_safe_load_npy', '_atomic_save_npy', '_atomic_save_npz',
        'mutation_cache_root', 'layer_head_value_context_and_attention',
        'compute_head_residue_features_for_sequence', 'compute_head_attention_row',
        'load_or_compute_target_residue_features', 'load_or_compute_attention_row',
        'mint_partner_representations_and_weights',
        'load_or_compute_mint_partner_representations_and_weights',
    }
    common_globals = dict(shared, DEVICE=str(device), WORK_DIR=Path(cache_root))
    common = _definitions(Path(source_dir)/SOURCE_PATHS['common.py'], common_names, common_globals)
    base_names = {
        'MAX_MINT_TOKENS', 'MAX_MUT_RESIDUES', 'MAX_TOTAL_RESIDUES',
        'TARGET_ID_COL', 'INTERACTOR_ID_COL', 'TARGET_SEQ_COL',
        'INTERACTOR_SEQ_COL', 'POSITION_COL', 'PPI_ID_COL', 'RESIDUE_ID_COL',
        '_extract_center_window', 'truncate_pair_for_models', '_make_sample_key', '_release_gpu_memory',
    }
    base = _definitions(Path(source_dir)/SOURCE_PATHS['ptm_support.py'], base_names, dict(shared))
    entry_names = {
        'ESM_LAYER', 'MINT_ATTN_LAYER', 'PARTNER_MINT_LAYER', 'K_SEQ',
        'TARGET_FEATURE_SPACE', 'USE_ATTENTION_LAYERNORM', 'TARGET_AGGREGATION',
        '_release_gpu_memory', 'build_attention_target_feature',
        'aggregate_partner_feature', 'build_features',
    }
    entry = _definitions(Path(source_dir)/SOURCE_PATHS['ptm_entry.py'], entry_names,
                         dict(shared, base=base, new_common=common))
    assert (common.HF_MODEL_ID, entry.ESM_LAYER, entry.MINT_ATTN_LAYER,
            entry.PARTNER_MINT_LAYER, entry.K_SEQ, entry.TARGET_FEATURE_SPACE,
            entry.USE_ATTENTION_LAYERNORM, base.MAX_MUT_RESIDUES,
            base.MAX_TOTAL_RESIDUES) == (
        'facebook/esm2_t33_650M_UR50D', 32, -1, 32, 5, 'context', True, 510, 1020)
    return SimpleNamespace(common=common, common_globals=common_globals, base=base, entry=entry)


def site_frame(sample, base):
    # Do not provide interface labels, contacts or structure to the extractor.
    return pd.DataFrame({
        base.TARGET_SEQ_COL: [sample.focal_sequence] * sample.focal_length,
        base.INTERACTOR_SEQ_COL: [sample.partner_sequence] * sample.focal_length,
        base.POSITION_COL: np.arange(1, sample.focal_length + 1),
        base.PPI_ID_COL: [sample.pair_id] * sample.focal_length,
        base.RESIDUE_ID_COL: np.arange(1, sample.focal_length + 1),
    })


class RepositoryReclipExtractor:
    def __init__(self, device, hf_path, mint_root, cache_root, source_dir):
        from transformers import AutoTokenizer, EsmModel
        mint_root = Path(mint_root).resolve()
        sys.path.insert(0, str(mint_root.parent))
        try:
            from mint.mint.data import Alphabet
            from mint.mint.helpers.extract import load_config
            from mint.mint.model.esm2 import ESM2 as MintESM2
        finally:
            sys.path.pop(0)
        self.api = author_api(cache_root, device, source_dir)
        # Resolve the same released model from the existing pinned offline cache.
        self.api.common_globals.update(AutoTokenizer=AutoTokenizer, EsmModel=EsmModel,
            HF_MODEL_ID=str(hf_path), Alphabet=Alphabet, load_config=load_config,
            MintESM2=MintESM2, MINT_CFG_PATH=mint_root/'data/esm2_t33_650M_UR50D.json',
            MINT_CHECKPOINT_PATH=mint_root/'mint.ckpt')
        self.hf_tokenizer, self.hf_model, self.hf_layer, _ = self.api.common.load_hf_esm2(self.api.entry.ESM_LAYER)
        self.mint_model, self.alphabet, n_layers = self.api.common.load_mint_model()
        self.mint_attention_layer = self.api.common._norm_single_layer(self.api.entry.MINT_ATTN_LAYER, n_layers)
        self.mint_representation_layer = self.api.common._norm_single_layer(self.api.entry.PARTNER_MINT_LAYER, n_layers)
        if (self.hf_model.config.num_hidden_layers, self.hf_model.config.hidden_size,
                self.hf_model.config.num_attention_heads, n_layers) != (33, 1280, 20, 33):
            raise ValueError('Not the released 650M ESM2/MINT architecture')
        self.frozen_modules = [self.hf_model, self.mint_model]
        for module in self.frozen_modules:
            module.eval().requires_grad_(False)

    @torch.no_grad()
    def extract(self, sample):
        matrix, keys, dims = self.api.entry.build_features(
            site_frame(sample, self.api.base), self.hf_tokenizer, self.hf_model,
            self.hf_layer, self.mint_model, self.alphabet,
            self.mint_attention_layer, self.mint_representation_layer, self.api.entry.K_SEQ)
        if matrix.shape != (sample.focal_length, 7680) or not np.isfinite(matrix).all():
            raise ValueError('Invalid released ReCLIP site features')
        if keys != [f'{sample.pair_id}||{i}' for i in range(1, sample.focal_length + 1)]:
            raise ValueError('Released feature row order changed')
        target_dim = dims['target_feature_dim']
        return dict(feature_protocol=PROTOCOL, feature_config=feature_config(),
            query_length=sample.focal_length, query_windows=[(0, sample.focal_length)],
            target_features=[torch.from_numpy(matrix[:, :target_dim].copy())],
            partner_features=[torch.from_numpy(matrix[:, target_dim:].copy()).unsqueeze(0)])


def site_logits(model, payload, device):
    if payload.get('feature_protocol') != PROTOCOL:
        raise ValueError('Old windowed features cannot be used with the repository protocol')
    if payload['query_windows'] != [(0, payload['query_length'])] or len(payload['partner_features']) != 1:
        raise ValueError('Expected exactly one feature per site, without window pooling')
    target, partner = payload['target_features'][0], payload['partner_features'][0]
    if partner.shape[0] != 1 or target.shape[0] != payload['query_length']:
        raise ValueError('Invalid site features')
    return model(torch.cat((target, partner[0]), dim=-1).to(device=device, dtype=torch.float32))
