# Ablation and generalization

- [Query position sensitivity](query_shift/)
- [Ablation of residue-centered representations](representation_ablation/)
- [Generalization to unseen interactions and proteins](generalization/)

Run the preparation and evaluation commands from the repository root with
Python 3.10 or later and the [evaluation dependencies](../common/requirements.txt):

```bash
python -m pip install -r scripts/common/requirements.txt
```

## Mutation record identities

The [mutation row keys](../../data/ablation/mutation_row_keys.csv.gz) identify
the 56,397 evaluated IntAct records in canonical row order. Each row includes
the target, partner, mutation, label and original stratified tenfold assignment.
Class IDs 0, 1, 2 and 3 denote no effect, disrupting, increasing and decreasing,
respectively. The [task archive](../../data/README.md) supplies the sequences.

The split reader reports explicit training, test and excluded indices per fold.

```bash
python -m scripts.ablation.folds unseen_protein_10fold
```
