# Binary PPI prediction

Binary PPI prediction uses the original [Bernett gold-standard partitions](https://doi.org/10.6084/m9.figshare.21591618.v4). They contain 163,192 training pairs, 59,260 validation pairs and 52,048 test pairs. The evaluation compares ReCLIP, MINT, PLMDA-PPI and PPLM-PPI on the same 40,622 test pairs with available scores from all four methods.

ReCLIP uses the three residues with greatest mean incoming ESM-2 attention as anchors in each protein. It computes a centrality-weighted mean of the three residue-centered vectors per direction and averages the two directed vectors before the binary classifier.

The training scripts in this directory implement ReCLIP-Anchor. The common-set evaluation uses saved test scores for MINT, PLMDA-PPI and PPLM-PPI.

## Inputs and evaluation

- [Common test pair IDs](../../../data/no_predefined_query/binary_ppi/common_eval_set_40622.csv.gz) identifies the fixed evaluation cohort.
- [Common-set AUROCs](../../../data/no_predefined_query/binary_ppi/auroc_common_set.csv) contains the four AUROCs and 95% bootstrap intervals.
- [Common-set ROC coordinates](../../../data/no_predefined_query/binary_ppi/roc_common_set.csv.gz) gives the curve points for all four methods.
- [Full-test ReCLIP AUROC](../../../data/no_predefined_query/binary_ppi/reclip_full_test_auroc.csv) reports the separate 52,048-pair result.
- [Paired comparison](../../../data/no_predefined_query/binary_ppi/comparison_common_set.csv) gives the two-sided Wald test using the paired bootstrap standard error for MINT and ReCLIP on the common cohort. The comparison gives P = 4.44e-18.

To evaluate score files, use CSV or gzip-compressed CSV with columns `protein_a,protein_b,label,score`. Each pair is matched without regard to the order of its protein identifiers. Supply the full test file for ReCLIP and scores covering the common set for the other methods. The command aligns scores by unordered pair, checks cohort sizes and labels and computes percentile intervals from 200 paired bootstrap draws at the protein-pair level, using seed 42. The full-test ReCLIP interval uses a separate set of 200 draws. The [row order indices](../../../data/no_predefined_query/binary_ppi/bootstrap_pair_order.npz) map sorted pair keys to the original prediction table order for both test sets.

```bash
python -m scripts.no_predefined_query.binary_ppi.evaluate_common_set \
  --reclip-anchor reclip.csv --mint mint.csv --plmda-ppi plmda.csv --pplm-ppi pplm.csv \
  --out-dir binary_ppi_evaluation
```

## Prepare pairs and extract features

Use the six official interaction files and accession-keyed `human_swissprot_oneliner.fasta` from the Bernett benchmark. Long proteins are scored in 510-residue windows at stride 255, with a final window ending at the last residue. Incoming attention is normalized within each window before averaging scores where windows overlap. Three anchors are selected by descending score, with lower residue indices first for ties.

Follow the [ESM-2 and MINT setup](../../../README.md#installation) for model extraction.

```bash
python -m scripts.no_predefined_query.binary_ppi.prepare_pairs bernett_benchmark pairs.csv
python -m scripts.no_predefined_query.binary_ppi.build_anchor_features \
  pairs.csv bernett_benchmark/human_swissprot_oneliner.fasta pair_features.npy
```

## Fit the binary readout

The [archived candidate configuration](xgb_candidates.json) records the four candidates, their sample-weight policies and the reported selection. The training command fits on Intra1, selects using AUROC, AUPRC and F1 on Intra0, and refits the selected classifier on Intra1 plus Intra0. The reported ReCLIP-Anchor run selected the balanced depth-5 configuration with 2,500 trees. Intra2 is evaluated after selection.

With `xgboost==3.1.3` installed, provide a pair CSV with `protein_a,protein_b,label,split`, where `split` is `Intra1`, `Intra0` or `Intra2`, and a precomputed symmetric feature matrix in matching row order.

```bash
python -m scripts.no_predefined_query.binary_ppi.train_xgb_binary \
  pairs.csv pair_features.npy --out-dir binary_ppi_readout
```
