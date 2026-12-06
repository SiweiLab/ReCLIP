# Extended Data Figure 2b

The pMHC analysis evaluates shifts of −2 through +2 residues from the peptide center on six held-out class I alleles. The mutation analysis evaluates shifts of −5, −2, −1, 0, +1, +2 and +5 residues on 55,417 records that support every shift. All plotted conditions use the same test records within each task. The horizontal baseline values come from the original unshifted benchmark comparisons.

## Result tables

- [pMHC AUROCs](pmhc_center_shift/results/auroc_by_shift_per_allele.csv) contains 30 allele–position rows with pointwise 95% DeLong intervals and two-sided paired DeLong P values relative to the center. Holm correction covers the 24 comparisons.
- [Mutation AUROCs](mutation_fixed_classifier_shift/results/shift_results_table.csv) contains the seven displayed results. Confidence intervals use 5,000 paired record resamples. The archived adjusted P values use the original family of 108 metric-by-shift comparisons. The shift AUROCs shown here use the original stratified tenfold test predictions.
- [Reference lines](results/reference_auroc.csv) records the comparison methods and AUROCs used as visual references.

## Evaluate query shifts

For pMHC, write a copy of the original class I train/test CSV for each offset, then run the existing [peptide ReCLIP pipeline](../../peptide/ReCLIP/esm2_peptide_reclip_crosspred_save.py) on that file. Use distinct dataset names for each allele and offset so that feature caches remain distinct.

```bash
python -m scripts.revision.ed2b_query_shift.prepare_pmhc class_i.csv class_i_shift_m2.csv --offset -2
python scripts/peptide/ReCLIP/esm2_peptide_reclip_crosspred_save.py --data-set class_i_shift_m2.csv --classifier xgb
```

The pMHC evaluation command accepts one row per held-out test record. Provide the columns `allele`, `row_id`, `label`, `score_-2`, `score_-1`, `score_0`, `score_1` and `score_2`. The scores are the positive-class probabilities aligned on the same record within each allele.

```bash
python -m scripts.revision.ed2b_query_shift.evaluate_pmhc pmhc_scores.csv pmhc_auroc.csv
```

For the mutation analysis, provide the `row_id,fold,label,method,p0,p1,p2,p3` schema described in the [ablation analysis](../fig5_ablation/). Use the canonical row index as `row_id` and the shift keys in the result table as `method`. Each method must have the 55,417 common records. The evaluator averages scores for repeated target, position, amino-acid substitution and partner keys, then assigns the averages back to the corresponding records before resampling.

```bash
python -m scripts.revision.ed2b_query_shift.evaluate_mutation mutation_shift_scores.csv mutation_shift_auroc.csv
```

The [eligible row table](mutation_fixed_classifier_shift/data/eligible_rows.csv.gz) fixes the test support. Generate the shifted features using the original IntAct TSV and the existing ESM-2 and MINT setup.

```bash
python -m scripts.revision.ed2b_query_shift.build_mutation_shift_features Mutation_IMEx_IntAct_clean.tsv shift_features
```

To score the shifted feature matrices, install `xgboost==3.1.3` and supply a CSV of `row_index` values, one matrix named after each shift key, and the ten saved center-query fold models named `fold_0.ubj` through `fold_9.ubj`:

```bash
python -m scripts.revision.ed2b_query_shift.score_fixed_mutation scripts/revision/ed2b_query_shift/mutation_fixed_classifier_shift/data/eligible_rows.csv.gz shift_features center_models mutation_shift_scores.csv
```

Input feature matrices use the row order of `eligible_rows.csv` and the original target crop. The query is moved within the original crop and the same set of IDs is used for every condition. Model files and feature caches are external inputs.

This command evaluates supplied fixed-classifier predictions. The archived table retains the original 108-test adjustment, while the command calculates the adjustment for the six AUROC contrasts in its input.
