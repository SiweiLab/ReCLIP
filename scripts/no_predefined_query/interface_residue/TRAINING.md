# Train ReCLIP on labeled protein pairs

ReCLIP uses frozen ESM-2 and MINT encoders and trains an MLP to predict which residues on each chain contact its partner. You supply the two sequences and their residue labels. Run the commands below from the repository root. To reproduce the benchmark tables using the six supplied score archives, follow the [saved-score instructions](README.md#reproduce-the-benchmark-tables-from-saved-scores).

## Prepare the records

Save one observed chain pair per row in `my_pairs.csv`. This example shows the columns used for training and assembling predictions.

```csv
pair_id,sequence_a,sequence_b,labels_a,labels_b,length_a,length_b,random_ppi_10fold
example_001,ACDE,FGHIK,0101,00100,4,5,0
```

Give each record a unique `pair_id`. For each chain, give the sequence in N-to-C order and its length in residues. Write one label per residue in the same order, preserving leading zeros. A `1` marks a residue in contact with the other chain in this record, and a `0` marks a non-contact residue. Each chain must have at least one positive residue, and each training partition must also contain negative residues.

Assign each record a test fold (0 through 9) in `random_ppi_10fold`. Both chains stay together. For test fold *k*, validation uses fold (*k* + 1) modulo 10 and training uses the other eight. Populate all ten folds for a full run. Compress the CSV and choose a fresh run directory.

```bash
gzip -c my_pairs.csv > my_pairs.csv.gz
task=scripts/no_predefined_query/interface_residue
records=my_pairs.csv.gz
run=runs/my_interface_dataset
```

To refit the manuscript models, set `records=data/no_predefined_query/interface_residue/records.csv.gz` and choose a separate run directory. The manuscript used all 38,400 records for cross-validation and selected the shared six-method comparison set during evaluation. [Benchmark labels and folds](README.md#labels-and-cross-validation)

## Set up the encoders

Use Python 3.11 with PyTorch, NumPy, pandas, tqdm and Transformers 4.40.2. Install a CUDA-enabled PyTorch build for GPU runs. The SPPIDER-seq comparator also uses Biopython, matplotlib, SciPy and statsmodels.

- Set `ESM_DIR` to the local directory containing the ESM-2 weights, configuration and tokenizer files from revision `08e4846e537177426273712802403f7ba8261b6c`. Both predictors use this snapshot. [ESM-2 snapshot](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c)
- For ReCLIP, set `MINT_ROOT` to the MINT checkout at commit `06694b7606e2d00b76ec58daf5c7aecdaf7cd283`. Name the directory `mint` and place the released `mint.ckpt` at its root. The feature extractor reads the PTM/site functions from this ReCLIP repository. The manuscript used those functions from commit `d24369dc3a8a206de8b9f1b028f2e262581731f6`. [MINT source](https://github.com/VarunUllanat/mint/tree/06694b7606e2d00b76ec58daf5c7aecdaf7cd283) · [MINT weights](https://huggingface.co/varunullanat2012/mint/blob/main/mint.ckpt)
- For SPPIDER-seq, set `SPPIDER_CLI` to the path of `cli/sppider_seq.py` from tag `v2.0-manuscript`. [SPPIDER-seq release](https://github.com/aporollo-lab/SPPIDER-seq/tree/v2.0-manuscript)

## Cache features and fit ReCLIP

Extract features once for all ten folds. For each focal residue, ReCLIP combines its ESM-2 attention neighborhood with its MINT representation of the partner into a 7,680-component vector. The cache identifies entries by ordered sequence pair. Use a separate cache directory if you change encoder weights or source versions. Full-dataset extraction requires substantial GPU time and disk space.

```bash
python "$task/train_reclip_mlp.py" --records "$records" --prepare-features \
    --cache "$run/cache" --esm-dir "$ESM_DIR" --mint-root "$MINT_ROOT" \
    --reclip-repo . --device cuda
```

Each fit needs a new output directory. To fit just one fold, replace the list of fold numbers with that fold.

```bash
for fold in 0 1 2 3 4 5 6 7 8 9; do
    python "$task/train_reclip_mlp.py" --records "$records" --cache "$run/cache" \
        --fold "$fold" --out "$run/reclip_mlp/fold_$fold" --device cuda || break
done
```

## Read the held-out predictions

Each fold writes `best.pt` (the head with the lowest validation loss) and `test_scores.npz` (probabilities for both chains of each held-out record). After all ten fits finish, combine their predictions into a new file.

```bash
python "$task/assemble_oof_scores.py" --records "$records" --fits "$run/reclip_mlp" \
    --method reclip_mlp --output "$run/reclip_mlp.npz"
```

To read probabilities for the first pair, use its offsets to select the residues of each chain. Each vector follows the order of the input sequence.

```python
import numpy as np

with np.load("runs/my_interface_dataset/reclip_mlp.npz", allow_pickle=False) as scores:
    i = 0
    print(scores["pair_ids"][i])
    for side in ("a", "b"):
        start, stop = scores[f"offsets_{side}"][i:i + 2]
        print(side, scores[f"scores_{side}"][start:stop])
```

The trainer scores labeled test folds. Scoring new unlabeled pairs with a saved head requires a separate inference implementation.

## Refit the SPPIDER-seq comparator

SPPIDER-seq caches frozen ESM-2 residue embeddings by sequence, retaining the original chunk boundaries. It calls the authors' embedding, interaction-model and chunk-merging functions. Use the same records and fold assignments for a comparison with ReCLIP.

```bash
python "$task/train_sppider_seq.py" --records "$records" --prepare-features \
    --cache "$run/cache" --esm-dir "$ESM_DIR" --sppider-cli "$SPPIDER_CLI" --device cuda
for fold in 0 1 2 3 4 5 6 7 8 9; do
    python "$task/train_sppider_seq.py" --records "$records" --cache "$run/cache" \
        --fold "$fold" --out "$run/sppider_seq/fold_$fold" \
        --sppider-cli "$SPPIDER_CLI" --device cuda || break
done
```

After all folds finish, assemble the SPPIDER-seq probabilities.

```bash
python "$task/assemble_oof_scores.py" --records "$records" --fits "$run/sppider_seq" \
    --method sppider_seq --output "$run/sppider_seq.npz"
```

## Training protocol

Each fold starts with a fresh head. Its initial output bias is the log odds of a positive residue in the training chains. The ReCLIP MLP has a 1,024-unit hidden layer, GELU and dropout of 0.2. SPPIDER-seq fits its released 16-head interaction model, including cross-attention, layer normalization and the classifier, with the ESM-2 backbone frozen.

Both trainers use seed 42, FP32, unweighted binary cross-entropy and AdamW (learning rate 0.001, weight decay 0.0001). Each epoch shuffles whole chain directions. The trainer accumulates summed losses until at least 512 residues have contributed or the epoch ends, then divides the gradients by the actual residue count and takes one optimizer step. It stops after ten epochs without a strict improvement in validation loss per residue or after 50 epochs. The benchmark used CUDA with TF32 disabled. Results can vary with hardware and software versions.
