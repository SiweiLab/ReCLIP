# Ablation of residue-centered representations

## Comparisons

- **Representation components.** Compare ReCLIP, mean-pooled ESM-2 and MINT embeddings, Intra-protein and Inter-protein on the original stratified tenfold mutation evaluation. The reported P values compare ReCLIP with Intra-protein.
- **Partner-dependent outcomes.** Evaluate 1,679 mutation–interaction records for which the same mutation has different annotated outcomes across partners. The [record and fold table](../../../data/ablation/representation_ablation/partner_dependent_1679.csv) contains the retained records and their fivefold assignment. Mutation identity uses the target, position, reference amino acid and substituted amino acid. Each represented outcome has at least two records and the largest class count is at most four times the smallest within each mutation. The split groups records by ordered target–partner protein pair. The ROC comparison includes six methods, with the displayed P value comparing ReCLIP with Intra-protein.
- **Neighborhood controls.** Compare the learned neighborhood with the queried residue, a size-matched local-sequence neighborhood and a random neighborhood. The random control includes the queried residue and four other residues per attention head, using seeds 13, 37 and 71. The reported P values compare ReCLIP with the queried-residue control.
- **Per-class performance.** Report one-vs-rest AUROC, AUPRC, balanced accuracy, precision and F1 for the disrupting, decreasing and increasing classes. The balanced accuracy axis is labeled `Balanced acc.` in the figure. [Per-class results](../../../data/ablation/representation_ablation/per_class_metrics.csv)

## Evaluate and inspect results

The [result tables](../../../data/ablation/representation_ablation/) contain the points, intervals, paired comparisons and exact ROC coordinates. AUROC integrates the mean one-vs-rest ROC over pooled out-of-fold scores. AUPRC, balanced accuracy, precision and F1 use fold means. Overall balanced accuracy is macro recall. Per-class balanced accuracy averages sensitivity and specificity. CIs use 200 paired record draws. The baseline intervals for the partner-dependent subset use 197 valid draws out of 200 attempts. The source comparisons retain the full Holm families of 12, 6 and 90 for representation components, partner-dependent outcomes and neighborhood controls, respectively.

Recalculate metrics for matched predictions with one row per method and test record. The input columns are `row_id,fold,label,method,p0,p1,p2,p3`. Class order and row identities are described in the [record identities](../README.md#mutation-record-identities). The first method is the comparison reference.

```bash
python -m scripts.ablation.evaluate_multiclass scores.csv \
  --methods reclip queried_residue_only local_sequence_neighborhood random_neighborhood \
  --average-method random_neighborhood=random_neighborhood_seed13,random_neighborhood_seed37,random_neighborhood_seed71 \
  --protocol mutation_random_10fold --seed 20261027 --out-dir ablation_evaluation
```

The random control averages seed-level metrics within each paired resample. Pass `--outcome disrupting --outcome decreasing --outcome increasing` for the per-class metrics. The evaluator applies Holm correction to the comparisons it computes.

## Extract representations and fit a matched readout

The feature builder uses the existing ESM-2 and MINT setup and the original IntAct TSV. Select one representation at a time. For the random control, generate and fit each seed separately.

```bash
python -m scripts.ablation.representation_ablation.build_features \
  Mutation_IMEx_IntAct_clean.tsv features.npy --method local_sequence_neighborhood
```

With `xgboost==3.1.3` installed and the desired representation prepared as a NumPy feature matrix in the canonical row order, fit the matched classifier and save its out-of-fold predictions:

```bash
python -m scripts.ablation.fit_mutation_readout features.npy reclip_scores.csv \
  --protocol mutation_random_10fold --method reclip
```

Use `group_5fold` for the partner-dependent subset. Select `--method mint` in the feature builder to generate the baseline's concatenated mutant and wild-type MINT pair embeddings. The readout uses the [fixed XGBoost settings](../../common/xgb_params.json). SWING and BERT-baseline tables were evaluated from their out-of-fold scores.
