# Revised manuscript analyses

These analyses accompany the revised manuscript *Learning residue-level context for modeling protein-protein interactions*.

| Panel | Analysis |
| --- | --- |
| Extended Data Fig. 2b | [Sensitivity to query residue selection](ed2b_query_shift/) |
| Extended Data Fig. 2c | [Binary PPI prediction without a predefined query](ed2c_binary_ppi_gold_standard/) |
| Fig. 5 | [Ablation of residue-centered representations](fig5_ablation/) |
| Extended Data Fig. 3a–b | [Generalization to unseen interactions and proteins](ed3_generalization/) |

## Run the analyses

The preparation and evaluation commands use Python 3.10 or later. Install their dependencies with:

```bash
python -m pip install -r scripts/revision/requirements.txt
```

Each panel README lists the commands, required inputs and result tables.

Install Matplotlib to run the [Extended Data Fig. 2c ROC](ed2c_binary_ppi_gold_standard/#plot-extended-data-figure-2c) and [Fig. 5d radar](fig5_ablation/#plot-figure-5d) scripts:

```bash
python -m pip install "matplotlib>=3.6"
```

## Mutation record identities

`data/mutation_row_keys.csv.gz` identifies the 56,397 evaluated IntAct records in canonical row order. It contains the target, partner, mutation, label and original stratified tenfold assignment. Class IDs 0, 1, 2 and 3 denote no effect, disrupting, increasing and decreasing, respectively. The data archive linked from the [root README](../../README.md#data-and-artifacts) supplies the sequence inputs.

The split reader exposes each fold as explicit training, test and excluded row-index arrays. Run, for example:

```bash
python -m scripts.revision.folds unseen_protein_10fold
```
