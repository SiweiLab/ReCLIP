# Partner-conditioned interface-residue prediction

This benchmark compares six methods for predicting which residues on one chain contact a specified partner chain. DIPS-Plus v1.1 supplied 38,400 experimental chain-pair records. The comparison set is the 36,022 records scored by all six methods. [DIPS-Plus release](https://doi.org/10.5281/zenodo.5134732)

## Reproduce the result tables

From this directory, run the following commands with Python 3.11 or later. The six sets of residue scores, the labels and the held-out fold assignments are included. This step runs on CPU.

```bash
python -m pip install -r requirements.txt
python reproduce.py --from-scores
```

The command writes the [mean chain AUROC and 95% interval for each method](../../../data/no_predefined_query/interface_residue/auroc_per_chain_mean.csv), the [mean ROC curves](../../../data/no_predefined_query/interface_residue/roc_per_chain_mean.csv) and the [paired ReCLIP versus AlphaFold 3 comparison](../../../data/no_predefined_query/interface_residue/auroc_comparison.csv). The default output directory is `outputs/`. To write the tables elsewhere, pass `--output DIR`.

## Labels and cross-validation

For each experimental chain pair, DIPS-Plus reports contacts between residues whose closest heavy atoms are less than 6 Å apart. A residue is labeled 1 if it participates in any reported contact with the partner and 0 otherwise. We evaluated both chains. [Data and file formats](../../../data/no_predefined_query/interface_residue/README.md)

In `random_ppi_10fold`, we shuffled individual records with seed 42 and assigned them to ten equal folds, keeping both directions of a record together. Separate observations of the same two sequences could fall in different folds. For test fold *k*, fold *(k + 1) mod 10* served for validation, and the other eight served for training (3,840 test, 3,840 validation and 30,720 training records). Each record contributed held-out predictions once.

## Residue predictions

| Method key | Source of each residue prediction |
| --- | --- |
| `reclip_mlp` | We treated each residue as a query, extracted its partner-conditioned ReCLIP representation using frozen ESM-2 and MINT encoders, and trained an MLP on the training folds. |
| `sppider_seq` | We froze ESM-2 and retrained the released SPPIDER-seq task architecture on the same folds. |
| `alphafold3` | We folded each protein pair without structural templates and extracted native interchain contact probabilities from the highest-ranked AlphaFold 3 prediction. |
| `pplm_contact` | We supplied independently predicted AlphaFold 3 monomers and the model's MSAs to the released PPLM-Contact ensemble. |
| `plmda_ppi` | We supplied the predicted monomers and separate chain MSAs to the released PDB-trained PLMDA-PPI model. |
| `msa_pairformer` | We used the authors' protein-pair notebook and extracted the block of the full contact matrix with chain A residues as rows and chain B residues as columns. |

For each of the four pretrained contact predictors, the residue score is the maximum predicted contact probability over partner-chain residues. Thus the row maxima score chain A and the column maxima score chain B. [Contact-map conversion](contact_to_interface_score.py) · [Neural model training](TRAINING.md)

## AUROC and uncertainty

We calculated the empirical AUROC separately for each chain containing both interface and non-interface residues. Of the 72,044 chain directions, 72,023 met this condition. The reported AUROC is their arithmetic mean. For the mean ROC curve, we interpolated each eligible chain's ROC curve on the same 401-point false-positive-rate grid and averaged the true-positive rates.

We resampled 36,022 whole chain-pair records with replacement 5,000 times (seed 42), keeping the two chains and all six methods together in each draw. The 95% interval uses the 2.5th and 97.5th percentiles. The significance test compares ReCLIP with AlphaFold 3, the highest-scoring comparator. Its two-sided Wald test divides the observed mean AUROC difference by the standard deviation of the paired bootstrap differences. The original report applied Holm correction across six metrics and two splits. The figure reports *P* < 1.0 × 10⁻²⁰⁰. [Statistical inputs](../../../data/no_predefined_query/interface_residue/README.md)
