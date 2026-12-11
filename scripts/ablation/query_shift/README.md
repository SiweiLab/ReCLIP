# Sensitivity to query residue selection

The pMHC analysis evaluates shifts of −2 through +2 residues from the peptide center on six held-out class I alleles. The mutation analysis evaluates shifts of −5, −2, −1, 0, +1, +2 and +5 residues on 55,417 records that support every shift. All plotted conditions use the same test records within each task. The horizontal baseline values come from the original unshifted benchmark comparisons.

## Result tables

- [pMHC AUROCs](../../../data/ablation/query_shift/auroc_by_shift_per_allele.csv) contains 30 allele–position rows with pointwise 95% DeLong intervals and two-sided paired DeLong P values relative to the center. Holm correction covers the 24 comparisons.
- [Mutation AUROCs](../../../data/ablation/query_shift/shift_results_table.csv) reports seven AUROCs from the stratified tenfold test predictions. The 95% intervals use 200 paired record bootstrap draws. The table gives Holm-adjusted P values from 108 metric-by-shift comparisons.
- [Reference lines](../../../data/ablation/query_shift/reference_auroc.csv) records the comparison methods and AUROCs used as visual references.

## Evaluate query shifts

For pMHC, write a copy of the original class I train/test CSV for each offset, then run the existing [peptide ReCLIP pipeline](../../peptide/ReCLIP/esm2_peptide_reclip_crosspred_save.py) on that file. Use distinct dataset names for each allele and offset so that feature caches remain distinct.

```bash
python -m scripts.ablation.query_shift.prepare_pmhc class_i.csv class_i_shift_m2.csv --offset -2
python scripts/peptide/ReCLIP/esm2_peptide_reclip_crosspred_save.py --data-set class_i_shift_m2.csv --classifier xgb
```

The pMHC evaluation command accepts one row per held-out test record. Provide the columns `allele`, `row_id`, `label`, `score_-2`, `score_-1`, `score_0`, `score_1` and `score_2`. The scores are the positive-class probabilities aligned on the same record within each allele.

```bash
python -m scripts.ablation.query_shift.evaluate_pmhc pmhc_scores.csv pmhc_auroc.csv
```

For the mutation analysis, provide one score vector per shift for each of the 55,417 common records. Use the [ablation input schema](../representation_ablation/) with the canonical row index as `row_id` and the shift key as `method`. Records that share a target, position, amino-acid substitution and partner receive their group mean score before resampling. The command applies Holm correction to the six shift-versus-center AUROC comparisons.

```bash
python -m scripts.ablation.query_shift.evaluate_mutation mutation_shift_scores.csv mutation_shift_auroc.csv
```

Generate the shifted features from the IntAct TSV using ESM-2 and MINT. The matrices follow the [eligible row table](../../../data/ablation/query_shift/eligible_rows.csv.gz). Each record keeps its original target crop across shifts.

```bash
python -m scripts.ablation.query_shift.build_mutation_shift_features Mutation_IMEx_IntAct_clean.tsv shift_features
```

To score the shifted feature matrices, install `xgboost==3.1.3` and supply a CSV of `row_index` values, one matrix named after each shift key, and the ten saved center-query fold models named `fold_0.ubj` through `fold_9.ubj`:

```bash
python -m scripts.ablation.query_shift.score_fixed_mutation data/ablation/query_shift/eligible_rows.csv.gz shift_features center_models mutation_shift_scores.csv
```

## Peptide–MHC benchmark availability

Benchmark results involving NetMHCpan 4.1b are temporarily withheld pending confirmation of publication permissions under the DTU academic software license. These results will be made available upon receipt of the necessary authorization.
