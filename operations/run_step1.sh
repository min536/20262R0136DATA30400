#!/usr/bin/env bash
# Step 1 of docs/NEXT_DIRECTIONS_20261110.md on CPU: helper self-test, U50 reproduction, error decomposition.
# Usage (from anywhere): bash operations/run_step1.sh [DATA_DIR]
# Writes a new folder runs/step1_<timestamp>/. Reads saved scores only: no training, no test output, no submission.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
data="${1:-../project_release}"
python_bin="${PYTHON_BIN:-.venv-rerank/bin/python}"
out="runs/step1_$(date +%Y%m%d_%H%M%S)"
export PYTHONPATH="$root/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONHASHSEED=42
mkdir -p "$out"

echo "[1/3] helper self-test"
"$python_bin" operations/u50_error_decomposition.py self-test

echo "[2/3] U50 reproduction (stops if the DEV ranks differ from the 2026-11-07 record)"
"$python_bin" operations/u50_feature_eval.py baseline \
  --data-dir "$data" --baseline runs/bm25_baseline_20261028 \
  --plan experiments/u50_feature_eval.json --output "$out/baseline" 2>&1 | tee "$out/baseline.log"

echo "[3/3] error decomposition"
"$python_bin" operations/u50_error_decomposition.py run \
  --data-dir "$data" --baseline runs/bm25_baseline_20261028 \
  --plan experiments/u50_error_decomposition.json --u50 "$out/baseline/u50_dev.npz" \
  --tokens prepared/tokens_20261102_clean --vocab caches/bert_base_86b5e093/vocab.txt \
  --output "$out/decomposition" 2>&1 | tee "$out/decomposition.log"

echo "Done. Summaries: $out/baseline/summary.json and $out/decomposition/summary.json"
