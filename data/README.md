# Datasets and evaluation inputs

The source release stores the runnable task datasets as compressed tar archives
to keep the Git checkout compact.

Included archives:

- `ClassI_Model.tar.gz`
- `four_classes_mutation.tar.gz`
- `MixedClass_Model.tar.gz`
- `ptm.tar.gz`

Extract them from the repository root before running training or feature
generation scripts:

```bash
tar -xzf data/ClassI_Model.tar.gz
tar -xzf data/four_classes_mutation.tar.gz
tar -xzf data/MixedClass_Model.tar.gz
tar -xzf data/ptm.tar.gz
```

These archives intentionally exclude AlphaMissense, AlphaFold, PrimateAI, and
local backup outputs. Model checkpoints such as `mint/mint.ckpt` are still
downloaded separately as described in the root README.

## Evaluation inputs

| Directory | Contents |
| --- | --- |
| [Ablation](ablation/) | Mutation record keys, eligible rows for query shifts, the partner-dependent subset and fold assignments |
| [Binary PPI](no_predefined_query/binary_ppi/) | Common test pair identifiers and the row order for paired resampling |
| [Interface residues](no_predefined_query/interface_residue/) | Labels, folds, six sets of residue scores and the companion tests for Holm adjustment |
| [Biological interpretation](biological_interpretation/) | Residue selections, annotations, coordinates, paired distances and mapped allosteric sites |

Use the [task scripts](../scripts/) to calculate the metrics and write the output tables locally.
