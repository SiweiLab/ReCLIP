<div align="center">
  <h1>
    <img src="docs/assets/readme/reclip_logo.png" width="82" align="middle" alt="ReCLIP logo">
    <span>ReCLIP</span>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  </h1>
</div>

<h2 align="center">Learning residue-level context for modeling protein-protein interactions</h2>

<p align="center">
  <a href="https://doi.org/10.64898/2026.06.01.729118"><strong>Read the bioRxiv preprint</strong></a>
</p>

ReCLIP (<u>Re</u>sidue-level <u>C</u>ontext <u>L</u>earning for
<u>I</u>nteracting <u>P</u>roteins) is a transformer-based framework for
modeling protein-protein interactions (PPIs) at residue resolution. Instead of
compressing an interacting protein pair into a single global embedding, ReCLIP
asks which residues around a site of interest and which interaction partner
residues are most informative for the interaction outcome.

This repository contains the source code, baseline implementations, ablation
analyses, and compressed task data used for the ReCLIP manuscript.

<br>

<p align="center">
  <strong>Overview of ReCLIP for residue-centered modeling of protein-protein interactions (PPIs)</strong>
</p>

<p align="center">
  <img src="docs/assets/readme/overview.png" width="760" alt="overview of ReCLIP">
</p>

<p align="center">
  <a href="#highlights">Highlights</a> |
  <a href="#main-results">Main Results</a> |
  <a href="#repository-layout">Layout</a> |
  <a href="#system-requirements">Requirements</a> |
  <a href="#installation">Installation</a> |
  <a href="#running-key-pipelines">Examples</a> |
  <a href="#data-and-artifacts">Artifacts</a> |
  <a href="#citation">Citation</a>
</p>

## Highlights

- **Mutation effect prediction:** ReCLIP predicts mutation-induced interaction perturbations across four effect classes.
- **PTM effect prediction:** ReCLIP generalizes to interaction perturbations that do not require explicit sequence changes.
- **Peptide-MHC binding prediction:** ReCLIP supports zero-shot prediction across unseen MHC alleles.
- **Biological interpretation:** ReCLIP-prioritized residues capture structurally and functionally coherent residue contexts.
- **Clinical application:** ReCLIP identifies clinically relevant interaction perturbations from human variant annotations.

## Main Results

| ReCLIP application | Key capability | Performance |
| --- | --- | --- |
| Mutation effect prediction | Predict mutation-induced interaction perturbations | AUROC = 0.973 |
| PTM effect prediction | Generalize beyond explicit sequence changes | AUROC = 0.822 |
| Peptide-MHC binding | Robust zero-shot prediction on unseen alleles | AUROC up to 0.972 |

<details>
<summary>Mutation effect prediction</summary>

<br>

<p align="center">
  <strong>ReCLIP accurately predicts mutation-induced perturbations to PPIs</strong>
</p>

<p align="center">
  <img src="docs/assets/readme/mutation_perturbations.png" width="820" alt="mutation effect prediction benchmark">
</p>

</details>

<details>
<summary>PTM effect prediction</summary>

<br>

<p align="center">
  <strong>ReCLIP generalizes to PTM-regulated interaction perturbations</strong>
</p>

<p align="center">
  <img src="docs/assets/readme/ptm_perturbations.png" width="760" alt="PTM effect prediction benchmark">
</p>

</details>

<details>
<summary>Peptide-MHC binding prediction</summary>

<br>

<p align="center">
  <strong>ReCLIP enables zero-shot prediction of peptide-MHC binding</strong>
</p>

<p align="center">
  <img src="docs/assets/readme/peptide_mhc_binding.png" width="760" alt="peptide-MHC binding prediction benchmark">
</p>

</details>

<details>
<summary>Representation ablation</summary>

<br>

<p align="center">
  <strong>Ablation of residue-centered representations for interaction perturbation prediction</strong>
</p>

<p align="center">
  <img src="docs/assets/readme/representation_ablation.png" width="820" alt="Ablation of residue-centered representations">
</p>

</details>

<details>
<summary>Biological interpretation</summary>

<br>

<p align="center">
  <strong>ReCLIP captures biologically meaningful residue contexts</strong>
</p>

<p align="center">
  <img src="docs/assets/readme/biological_interpretation.png" width="760" alt="biological interpretation analysis">
</p>

</details>

<details>
<summary>Clinical application</summary>

<br>

<p align="center">
  <strong>ReCLIP identifies clinically relevant interaction perturbations</strong>
</p>

<p align="center">
  <img src="docs/assets/readme/clinvar.png" width="760" alt="ClinVar clinical application analysis">
</p>

</details>

## Repository Layout

```text
scripts/
  four_classes_mutation/        Mutation pipelines and retained baselines
  ptm/                          PTM pipelines and retained baselines
  peptide/                      Peptide-MHC pipelines and retained baselines
  clinvar/                      ClinVar interaction perturbation inference
  ablation/                     Query shifts, representation ablations and generalization
  no_predefined_query/          Binary PPI and interface-residue prediction without predefined queries
  biological_interpretation/    Learned neighborhoods and allosteric analysis
  common/                       Shared feature, metric and table utilities

data/                           Task archives, fold assignments and evaluation inputs
docs/assets/readme/             README-ready rendered manuscript figures
requirements.txt                Core Python dependencies for repository scripts
```

The main ReCLIP implementations are under the task-level `ReCLIP/`
subdirectories. The release excludes earlier binary mutation pipelines, legacy
cross-attention experiments, ESM-pLM/ESum-pLM folders, and global-embedding and
local automation experiment scripts.

See [Ablation and generalization](scripts/ablation/),
[Prediction without predefined query residues](scripts/no_predefined_query/) and
[Biological interpretation](scripts/biological_interpretation/) for commands and
inputs. The datasets and evaluation inputs are listed in [`data/`](data/).

## System Requirements

ReCLIP targets **64-bit Linux**, including Ubuntu. The table describes the
original training environment. See [task environments](#task-environments)
for the Python versions used by the evaluation scripts.

| Component | Version or requirement |
| --- | --- |
| Operating system | 64-bit Linux, including Ubuntu; use a release supported by the selected NVIDIA driver and CUDA stack |
| Python | 3.8 |
| PyTorch | 1.12.1 |
| CUDA Toolkit | 11.3.1 for GPU acceleration |
| GPU | Tested on NVIDIA A100 40GB and NVIDIA T4; other NVIDIA CUDA-capable GPUs are expected to work |
| CPU-only execution | Supported by the available device flags, but substantially slower for feature extraction |

Reference versions for the shared scientific-computing stack are NumPy 1.21.2,
pandas 1.3.5, scikit-learn 1.0.2, SciPy 1.7.1, Biopython 1.79,
FairScale 0.4.3, OmegaConf 2.3.0, and Einops 0.7.0. ReCLIP additionally
requires Transformers 4.40.0 or later and tqdm 4.60.0 or later, as specified in
[`requirements.txt`](requirements.txt), together with XGBoost for the validated
classifier pipelines.

CUDA is not strictly required. For GPU execution, use a PyTorch build compatible
with the installed NVIDIA driver and CUDA runtime. Systems without an NVIDIA GPU
can use the supported `--device cpu` or `--xgb-device cpu` options where
available. GPU compatibility also depends on available device memory; sequence
length and batch size determine the peak memory requirement.

## Installation

Create an isolated Python environment, then install the core dependencies. If
you use CUDA, install the PyTorch build that matches your driver before running
the full feature builders.

```bash
git clone https://github.com/SiweiLab/ReCLIP.git
cd ReCLIP

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install xgboost fairscale omegaconf einops biopython
```

The ReCLIP feature builders also use the MINT codebase and checkpoint. MINT is
an external dependency and is not vendored in this repository. Clone it into the
repository root and keep the checkpoint at `mint/mint.ckpt`, which is the
default path used by the scripts:

```bash
git clone https://github.com/VarunUllanat/mint.git mint
wget -O mint/mint.ckpt \
  https://huggingface.co/varunullanat2012/mint/resolve/main/mint.ckpt
```

### Task environments

For the ablation, generalization and interface examples, use Python 3.11.
Follow the [ablation](scripts/ablation/), [interface](scripts/no_predefined_query/interface_residue/)
and [biological interpretation](scripts/biological_interpretation/) instructions
in separate environments to accommodate their NumPy and SciPy versions.
The main pipelines use `hist` with the `device` parameter in XGBoost 2.0 and
later, and the legacy histogram settings in XGBoost 1.x.

The PTM, peptide ReCLIP and SWING batch scripts use the active Python
environment. To select a Conda environment, set `ENV_NAME` and optionally
`CONDA_BIN`. The [SWING launcher](scripts/peptide/SWING/run_all_swing_save.sh)
accepts CSV paths as positional arguments. Its default inputs are the two
class I de novo CSVs. Supply class II CSVs separately for class II runs.
SWING also requires Gensim and Matplotlib.

### Typical installation time

Installation typically takes **5–10 minutes** on a standard desktop computer,
including downloading the required checkpoint. The actual time depends mainly
on network speed.

If you are running on a machine without CUDA, pass the available `--device` or
`--xgb-device` options where supported. Full feature extraction is substantially
faster on a GPU because both ESM2 and MINT are large protein language models.

Before running the main pipelines, extract the bundled dataset archives from the
repository root:

```bash
tar -xzf data/four_classes_mutation.tar.gz
tar -xzf data/ptm.tar.gz
tar -xzf data/ClassI_Model.tar.gz
tar -xzf data/MixedClass_Model.tar.gz
```

The archives exclude AlphaMissense, AlphaFold, PrimateAI, and local backup
outputs.

## Running Key Pipelines

Run commands from the repository root unless a script-specific README says
otherwise.

### XGBoost settings

The mutation, PTM and peptide–MHC pipelines use the same
[fixed tree settings and seed](scripts/common/xgb_params.json). Mutation uses
the four-class `multi:softprob` objective. PTM and peptide–MHC use
`binary:logistic` with class weighting computed from the training labels.

### Expected runtime

Typical demo runtimes fall into two categories:

- **End-to-end workflow:** Feature extraction, classifier training, and
  dataset-level inference take approximately **1–2 hours** in total.
- **Pretrained single-sample inference:** Using existing trained weights to
  predict one sample takes approximately **5–15 seconds**, including loading the
  weights and running inference.

These are approximate wall-clock times. Actual runtime varies with hardware,
sequence length, dataset size, network speed for any first-run downloads, and
whether reusable features are already cached. CPU-only execution can take
substantially longer than GPU-accelerated execution.

### Mutation effect prediction

```bash
python scripts/four_classes_mutation/ReCLIP/run_reclip_prediction_save.py \
  --classifier xgb
```

Outputs include fold metrics, metadata, grouped predictions, and out-of-fold
predictions.

### PTM effect prediction

```bash
python scripts/ptm/ReCLIP/esm2_ptm_reclip_prediction_save.py \
  --classifier xgb
```

Outputs are written to `Results/` and `ptm_result_reclip/`.

### Peptide-MHC binding prediction

```bash
python scripts/peptide/ReCLIP/esm2_peptide_reclip_crosspred_save.py \
  --data-set data/ClassI_Model/ClassI_crossval_HLA-A02:02_210.csv \
  --classifier xgb
```

See the [NetMHCpan 4.1b comparison](scripts/peptide/netmhcpan/) for instructions on building the matched test set and computing per-allele AUROCs with paired bootstrap intervals.

### ClinVar interaction perturbation inference

ClinVar inference uses the [released mutation head](https://huggingface.co/RiverZ/reclip/tree/main/classifier_heads/mutation)
from fold 5 of the stratified tenfold IntAct evaluation (folds 0–9). The
separate [unseen-interaction evaluation](scripts/ablation/generalization/)
groups protein pairs into folds. The released head scores new interactions
without retraining or averaging the ten classifiers.

Use the MINT checkout and checkpoint from [Installation](#installation).
In a dedicated Python 3.11 environment with the project dependencies, use
the XGBoost version that serialized the classifier. The script verifies the
downloaded pickle's SHA-256 before loading it.

```bash
python -m pip install "numpy==1.26.4" "scikit-learn==1.5.2" "xgboost==1.6.2" "transformers==4.40.2"
model=reclip_mutation_xgb_best_fold5_by_ROC_AUC_macro_ovr.pkl
mkdir -p scripts/clinvar/checkpoints
wget -O "scripts/clinvar/checkpoints/$model" \
  "https://huggingface.co/RiverZ/reclip/resolve/main/classifier_heads/mutation/$model"

python scripts/clinvar/cross_attention_IntAct_mutation_xgb_inference_clinvar.py \
  --input clinvar_interactions.tsv \
  --model "scripts/clinvar/checkpoints/$model" \
  --output scored_interactions.tsv
```

Supply one interaction per row with `Mutated_Seq`, `Position` (one-based in
the mutated sequence) and `Interactor_Seq`. The default delimiter is a tab.
The [mutation feature builder](scripts/four_classes_mutation/ReCLIP/run_reclip_prediction_save.py)
uses ESM-2 layer index 32, attention layer normalization and five residues per
head. It concatenates 6,400 target context features with 1,280 MINT partner
features weighted by cross-attention. Use `--device cpu` for CPU-only inference.

The output includes `pred_class` and `proba_0` through `proba_3` in the order
no effect, disrupting, increasing and decreasing.

## Data and Artifacts

The repository is organized to keep reusable code and compressed task datasets
under version control while avoiding checkpoints and large local caches. Scripts
may create:

- `Results/`
- `Feature_cache/`
- `mutation_result_*`
- `ptm_result_*`
- `peptide_result_*`

These are runtime artifacts and are ignored by Git. The bundled data archives
contain the task inputs needed by the main scripts; MINT checkpoints and trained
task-specific classifier heads are external artifacts.

Release artifacts are hosted separately on Hugging Face:

https://huggingface.co/RiverZ/reclip

## Citation

The ReCLIP manuscript is available as a [bioRxiv preprint](https://doi.org/10.64898/2026.06.01.729118). Please cite:

```bibtex
@article{zhang2026learning,
  title = {Learning residue-level context for modeling protein-protein interactions},
  author = {Zhang, Zechuan and Yang, Zongxin and Liu, Anbang and Yu, Kun-Hsing and Zhao, Junhan and Yang, Yi and Neale, Benjamin and Chen, Siwei},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.06.01.729118},
  publisher = {Cold Spring Harbor Laboratory},
  url = {https://doi.org/10.64898/2026.06.01.729118}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
