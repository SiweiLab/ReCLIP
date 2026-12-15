# Partner-conditioned interface-residue prediction

ReCLIP takes a pair of protein sequences and predicts, for each residue on either chain, the probability that it contacts the other chain.

## Train on your own labeled pairs

Supply one row per pair with both sequences, their per-residue contact labels and a fold assignment. The training guide includes an example CSV, commands to extract features and fit the ReCLIP head, and a Python example for reading held-out predictions. [Training guide](TRAINING.md)

## Reproduce the benchmark tables from saved scores

The manuscript compares six methods on the 36,022 DIPS-Plus v1.1 records that all six scored, out of 38,400 experimental chain-pair records. To regenerate the three result tables on CPU, run these commands from the repository root with Python 3.11 or later. The repository includes the scores, labels and fold assignments. [DIPS-Plus release](https://doi.org/10.5281/zenodo.5134732)

```bash
task=scripts/no_predefined_query/interface_residue
python -m pip install -r "$task/requirements.txt"
python "$task/reproduce.py" --from-scores
```

The command writes three files to `scripts/no_predefined_query/interface_residue/outputs/`. Pass `--output DIR` to choose a different directory.

| Output | Contents |
| --- | --- |
| `auroc_per_chain_mean.csv` | Mean chain AUROC and 95% interval for each method |
| `roc_per_chain_mean.csv` | Mean ROC curves |
| `auroc_comparison.csv` | Paired comparison of ReCLIP and AlphaFold 3 |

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
