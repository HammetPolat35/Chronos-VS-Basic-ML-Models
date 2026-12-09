#!/usr/bin/env bash
# Reproduce the full day-ahead electricity forecasting experiment.
set -euo pipefail

# Run relative to this file, regardless of the current working directory.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

DEVICE="${DEVICE:-cuda}"
VENV="${VENV:-.venv}"
CONTEXT_LENGTH=8192

case "$DEVICE" in
    cuda) DEFAULT_CHRONOS_DIR="results/chronos" ;;
    cpu)  DEFAULT_CHRONOS_DIR="results/chronos_cpu" ;;
    *) echo "ERROR: DEVICE must be cuda or cpu." >&2; exit 1 ;;
esac
CHRONOS_DIR="${CHRONOS_DIR:-$DEFAULT_CHRONOS_DIR}"

# Validate the repository and all raw inputs before starting.
for file in requirements.txt unprocessed_data/preprocess.py \
    src/train.py src/evaluate.py src/chronos_predict.py src/final_report.py; do
    if [[ ! -f "$file" ]]; then
        echo "ERROR: Missing $file. Place this script in the repository root." >&2
        exit 1
    fi
done
for year in {2021..2026}; do
    if [[ ! -f "unprocessed_data/$year.csv" ]]; then
        echo "ERROR: Missing unprocessed_data/$year.csv" >&2
        exit 1
    fi
done

run() {
    printf '\n>>>'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

# Create the environment if necessary; do not upgrade installed packages.
if [[ ! -x "$VENV/bin/python" ]]; then
    run python3 -m venv "$VENV"
fi
PYTHON="$VENV/bin/python"
run "$PYTHON" -m pip install -r requirements.txt

# Fail early if CUDA was requested but is not available.
if [[ "$DEVICE" == cuda ]]; then
    run "$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable. Install CUDA-compatible PyTorch or run with DEVICE=cpu."'
fi

# 1. Prepare chronological training and test sets.
run "$PYTHON" unprocessed_data/preprocess.py --input unprocessed_data --output src

# 2. Tune on 2024 and refit XGBoost and LightGBM on 2021-2024.
run "$PYTHON" -m src.train --model all --calendar yes

# 3. Generate 2025-2026 tree-model and baseline forecasts.
run "$PYTHON" -m src.evaluate --model all --calendar yes

# 4. Zero-shot day-ahead forecasts; resume matching checkpoints if available.
run "$PYTHON" -m src.chronos_predict --variant chronos2_covariates \
    --device "$DEVICE" --context-length "$CONTEXT_LENGTH" --output-dir "$CHRONOS_DIR"
run "$PYTHON" -m src.chronos_predict --variant chronos2_univariate \
    --device "$DEVICE" --context-length "$CONTEXT_LENGTH" --output-dir "$CHRONOS_DIR"
run "$PYTHON" -m src.chronos_predict --variant chronos3 \
    --device "$DEVICE" --context-length "$CONTEXT_LENGTH" --chronos3-size small \
    --output-dir "$CHRONOS_DIR"

# 5. Merge hourly predictions and generate figures and metric tables.
run "$PYTHON" -m src.final_report --chronos-dir "$CHRONOS_DIR"

printf '\nExperiment completed successfully.\n'
printf 'Boosting results: results/calendar/\n'
printf 'Chronos results:  %s/\n' "$CHRONOS_DIR"
printf 'Final report:     results/final/\n'
