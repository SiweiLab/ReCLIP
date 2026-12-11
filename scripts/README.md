# Scripts Layout

The task-specific training and evaluation code lives under `scripts/`.

- `scripts/four_classes_mutation/`: four-class mutation pipelines and retained baselines.
- `scripts/ptm/`: PTM pipelines and retained baselines.
- `scripts/peptide/`: peptide-MHC pipelines and retained baselines.
- `scripts/clinvar/`: ClinVar interaction perturbation inference.
- [Ablation and generalization](ablation/): query shifts, representation controls and held-out evaluations.
- [Prediction without predefined query residues](no_predefined_query/): binary interaction prediction and interface-residue prediction.
- [Biological interpretation](biological_interpretation/): learned neighborhoods and allosteric analysis.
- `scripts/common/`: shared feature extraction, evaluation and table utilities.

Bundled experiment data and reference tables are under [`data/`](../data/).

Generated logs, caches, prediction tables, and model outputs are runtime
artifacts and are ignored by Git.
