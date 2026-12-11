# Generalization to unseen interactions and proteins

Both evaluations compare ReCLIP, MINT, SWING and BERT-baseline on the four-class task of predicting mutation-induced changes in protein interactions.

- **Unseen interactions** groups an unordered interacting protein pair into one fold. All 56,397 evaluated records are tested once.
- **Unseen proteins** holds out both proteins of each test interaction. For each fold, training uses records whose two endpoints are outside that fold, test uses records whose two endpoints are inside the fold and excluded records have one endpoint in the fold. The resulting test set contains 23,345 records across ten folds. The other 33,052 records never enter a test fold.

The unseen-protein analysis uses the original protein assignment and the corresponding ReCLIP and MINT out-of-fold predictions. ReCLIP has an AUROC of 0.676444 on the 23,345 test records (95% bootstrap CI 0.670793–0.683021).

## Files and reproduction

- [Unseen interactions indices](../../../data/ablation/generalization/unseen_pair_fold_indices.csv.gz) and [unseen proteins indices](../../../data/ablation/generalization/unseen_protein_fold_indices.csv.gz) explicitly store each fold's train, test and excluded row indices.
- [Mutation row keys](../../../data/ablation/mutation_row_keys.csv.gz) map the indices to individual records.
- [Result tables](../../../data/ablation/generalization/) include AUROC, AUPRC, balanced accuracy, precision, F1, exact ROC coordinates and the plotted paired comparisons.

```bash
python -m scripts.ablation.folds unseen_pair_10fold
python -m scripts.ablation.folds unseen_protein_10fold
```

AUROC integrates the mean one-vs-rest ROC over pooled out-of-fold predictions. Other metrics average the ten test folds. Intervals use 200 paired record bootstrap draws. For each metric, the figure compares ReCLIP with the highest-scoring displayed baseline. The P values in the result tables use Holm correction across 216 comparisons.

Supply out-of-fold scores in the [matched prediction format](../representation_ablation/#evaluate-and-inspect-results). The evaluator checks row IDs, labels and fold assignments against the bundled indices and applies Holm correction to the comparisons it computes. Use seed 20261126 for unseen interactions and 20261127 for unseen proteins.

```bash
python -m scripts.ablation.evaluate_multiclass unseen_protein_scores.csv \
  --methods reclip mint swing bert_baseline --protocol unseen_protein_10fold \
  --seed 20261127 --out-dir unseen_protein_evaluation
```

The [matched readout entry point](../representation_ablation/#extract-representations-and-fit-a-matched-readout) accepts `unseen_pair_10fold` and `unseen_protein_10fold` as protocol arguments. ReCLIP and MINT use the representation feature builder with the `reclip` and `mint` options. SWING and BERT-baseline evaluation uses out-of-fold scores from the corresponding models. For fold-dependent baseline features, fit the feature model or vocabulary using only the explicit training indices for that fold.
