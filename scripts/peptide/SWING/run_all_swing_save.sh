#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
FIG_DIR="${ROOT_DIR}/scripts/peptide/figure_plot"
SCRIPT_PATH="${ROOT_DIR}/scripts/peptide/SWING/cross_pred_save.py"
# Use the active Python environment unless a Conda environment was requested.
PYTHON_CMD=(python)
if [[ -n "${ENV_NAME:-}" || -n "${CONDA_BIN:-}" ]]; then
  PYTHON_CMD=("${CONDA_BIN:-conda}" run --no-capture-output -n "${ENV_NAME:-mint}" python)
fi

# Accept explicit dataset paths, including optional external Class II files.
if (( $# )); then
  DATASETS=("$@")
else
  DATASETS=(
    "${ROOT_DIR}/data/ClassI_Model/ClassI_denovo_H-2-IAg7_210.csv"
    "${ROOT_DIR}/data/ClassI_Model/ClassI_denovo_H-2-IEk_210.csv"
  )
fi
for ds in "${DATASETS[@]}"; do
  if [[ ! -f "$ds" || ! -r "$ds" ]]; then
    echo "Missing SWING input: $ds. Pass the paths to your dataset CSV files." >&2
    exit 2
  fi
done

mkdir -p "${FIG_DIR}"
fail_count=0

for ds in "${DATASETS[@]}"; do
  tag="$(basename "${ds}" .csv)"
  out_csv="${FIG_DIR}/SWING_${tag}_for_figure.csv"
  out_txt="${FIG_DIR}/SWING_${tag}_metrics.txt"

  echo "[swing] START ${tag} | $(date '+%F %T')"
  if "${PYTHON_CMD[@]}" "${SCRIPT_PATH}" \
    --data_set "${ds}" \
    --classifier XGBoost \
    --out_csv "${out_csv}" \
    --metric_txt "${out_txt}"; then
    echo "[swing] DONE  ${tag} | $(date '+%F %T')"
  else
    echo "[swing] FAIL  ${tag} | $(date '+%F %T')"
    fail_count=$((fail_count + 1))
  fi
done

echo "[swing] finished with fail_count=${fail_count}"
exit "${fail_count}"
