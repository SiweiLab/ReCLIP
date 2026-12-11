# Training the two supervised predictors

The supplied scores reproduce the benchmark tables. Use the commands below to refit ReCLIP and SPPIDER-seq from sequence. Run them from the interface-residue script directory. Both methods read `../../../data/no_predefined_query/interface_residue/records.csv.gz` and use all 38,400 records. The column `random_ppi_10fold` identifies each record's test fold. For test fold *k*, validation uses fold (*k* + 1) modulo 10 and training uses the other eight. Both chains stay together in every partition.

## Frozen inputs

Use Python 3.11 with PyTorch, NumPy, pandas, tqdm, Transformers 4.40.2, Biopython, matplotlib, SciPy and statsmodels. Install a CUDA-enabled PyTorch build for GPU runs. The scripts check the source and weight hashes used for the figure.

- **ESM-2.** Save the model weights, configuration and tokenizer files from revision `08e4846e537177426273712802403f7ba8261b6c` in `$ESM_DIR`. Both predictors use this snapshot. [ESM-2 weights and tokenizer](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c)
- **ReCLIP.** Set `$RECLIP_SRC` to the root of this repository. The feature adapter checks the three input source files against the hashes recorded for the benchmark. Set `$MINT_ROOT` to the MINT checkout at commit `06694b7606e2d00b76ec58daf5c7aecdaf7cd283` in a directory named `mint`, with the released `mint.ckpt` at its root. The feature adapter calls the pinned ReCLIP PTM/site functions once per focal residue. They use the target's ESM-2 attention neighborhood and its MINT representation of the partner. [MINT source](https://github.com/VarunUllanat/mint/tree/06694b7606e2d00b76ec58daf5c7aecdaf7cd283) · [MINT weights](https://huggingface.co/varunullanat2012/mint/blob/main/mint.ckpt)
- **SPPIDER-seq.** Set `$SPPIDER_CLI` to `cli/sppider_seq.py` from tag `v2.0-manuscript`. Its embedding, interaction-model and chunk-merging functions are called directly. [SPPIDER-seq release](https://github.com/aporollo-lab/SPPIDER-seq/tree/v2.0-manuscript)

Generate the frozen inputs once for all ten folds:

```bash
python train_reclip_mlp.py --prepare-features --cache cache --esm-dir "$ESM_DIR" \
    --mint-root "$MINT_ROOT" --reclip-repo "$RECLIP_SRC"
python train_sppider_seq.py --prepare-features --cache cache --esm-dir "$ESM_DIR" \
    --sppider-cli "$SPPIDER_CLI"
```

ReCLIP caches a 7,680-component feature vector per focal residue, keyed by the ordered sequences of its interacting pair. SPPIDER-seq caches the frozen ESM-2 residue embeddings by sequence, retaining the original chunk boundaries. Full-dataset feature extraction requires GPU time and substantial disk space. Existing cache files are reused across folds. The four frozen contact-map predictors have no training step here.

## Fit and score

```bash
for k in {0..9}; do
    python train_reclip_mlp.py --cache cache --fold "$k" --out "runs/reclip_mlp/fold_$k"
    python train_sppider_seq.py --cache cache --fold "$k" --out "runs/sppider_seq/fold_$k" \
        --sppider-cli "$SPPIDER_CLI"
done
python assemble_oof_scores.py --records ../../../data/no_predefined_query/interface_residue/records.csv.gz --fits runs/reclip_mlp \
    --method reclip_mlp --output reclip_mlp.npz
python assemble_oof_scores.py --records ../../../data/no_predefined_query/interface_residue/records.csv.gz --fits runs/sppider_seq \
    --method sppider_seq --output sppider_seq.npz
```

Each fold fits a fresh head and initializes its output bias to the log odds of an interface residue in the training chains. ReCLIP uses an MLP with a 1,024-unit hidden layer, GELU and dropout of 0.2. SPPIDER-seq fits its released 16-head interaction model, including cross-attention, layer normalization and the classifier. Only the ESM-2 backbone stays frozen for SPPIDER-seq.

Training uses seed 42, FP32, unweighted binary cross-entropy and AdamW (learning rate 0.001, weight decay 0.0001). The trainer shuffles whole chain directions each epoch. It accumulates their summed losses until at least 512 residues have contributed or the epoch ends, divides the gradients by the actual residue count and takes one optimizer step. It retains the epoch with the lowest validation loss per residue and stops after ten epochs without a strict improvement or after 50 epochs. The benchmark used CUDA with TF32 disabled. Floating-point results for a new fit can vary with hardware and software versions.

Each fold writes `best.pt` and `test_scores.npz` to a new output directory. The latter contains the selected head's held-out probabilities for both chains, keyed by record ID. The figure's shared comparison set is selected during evaluation, after generating out-of-fold predictions.
