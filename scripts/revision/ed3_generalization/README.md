# Extended Data Figure 3

Both panels evaluate mutation-induced interaction perturbation against ReCLIP, MINT, SWING and BERT-baseline on the same four-class task. The two protocols have fixed test membership.

- **Unseen interactions** groups an unordered interacting protein pair into one fold. All 56,397 evaluated records are tested once.
- **Unseen proteins** holds out both proteins of each test interaction. For each fold, training uses records whose two endpoints are outside that fold, test uses records whose two endpoints are inside the fold and excluded records have one endpoint in the fold. The resulting test set contains 23,345 records across ten folds. The other 33,052 records never enter a test fold.

The unseen-protein analysis uses the original protein assignment and the archived ReCLIP and MINT out-of-fold predictions aligned to that assignment. ReCLIP reaches an AUROC of 0.676444 on the 23,345 test records, with a 95% bootstrap interval of 0.670375–0.682334.

## Files and reproduction

- [Unseen interactions indices](data/unseen_pair_fold_indices.csv.gz) and [unseen proteins indices](data/unseen_protein_fold_indices.csv.gz) explicitly store each fold's train, test and excluded row indices.
- [Mutation row keys](../data/mutation_row_keys.csv.gz) map the indices to individual records.
- [Result tables](results/) include AUROC, AUPRC, balanced accuracy, precision, F1, exact ROC coordinates and the plotted paired comparisons.

```bash
python -m scripts.revision.folds unseen_pair_10fold
python -m scripts.revision.folds unseen_protein_10fold
```

AUROC integrates the mean one-vs-rest ROC over pooled out-of-fold predictions. Other metrics average the ten test folds. Intervals use 5,000 paired record bootstrap draws. The plotted comparisons use the highest-scoring displayed baseline for each metric.

To evaluate the original scores, supply the archived out-of-fold predictions in the same input schema as [Fig. 5](../fig5_ablation/#evaluate-and-inspect-results). The evaluation command verifies the supplied row IDs, labels and fold assignments against the bundled indices. The bootstrap seed was 20261126 for unseen interactions and 20261127 for unseen proteins. P values from the command use the supplied comparison family. The bundled tables retain the reported 216-comparison adjustment.

```bash
python -m scripts.revision.evaluate_multiclass unseen_protein_scores.csv \
  --methods reclip mint swing bert_baseline --protocol unseen_protein_10fold \
  --seed 20261127 --out-dir unseen_protein_evaluation
```

The [matched readout entry point](../fig5_ablation/#extract-representations-and-fit-a-matched-readout) accepts `unseen_pair_10fold` and `unseen_protein_10fold` as protocol arguments. ReCLIP and MINT use the Fig. 5 feature builder with the `reclip` and `mint` options. SWING and BERT-baseline evaluation uses out-of-fold scores from the corresponding models. For fold-dependent baseline features, fit the feature model or vocabulary using only the explicit training indices for that fold.
