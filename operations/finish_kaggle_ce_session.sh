#!/bin/bash
# After a Kaggle cross-encoder session: check the downloaded archive against its .sha256, unpack it into a new folder,
# refit U50 on DEV with each plan and compare each result with the current U50. Writes no test CSV and submits nothing.
#
#   operations/finish_kaggle_ce_session.sh RAW_DIR ARCHIVE RETRIEVED_DIR PLAN=OUTPUT [PLAN=OUTPUT ...]
#
# Masking session of 2026-11-17:
#   operations/finish_kaggle_ce_session.sh runs/kaggle_cm_s1_20261117_raw cm_results_small_s1-20261117.tar.gz \
#       runs/kaggle_cm_s1_20261117_retrieved \
#       configs/stage6_kaggle_ce_masking_tm.json=runs/stage6_masking_tm_20261117 \
#       configs/stage6_kaggle_ce_masking_nt.json=runs/stage6_masking_nt_20261117
# RETRIEVED_DIR must be the folder the plans point to. Set REFERENCE to compare against another dev_ranks.npz.
set -euo pipefail
raw="$1"; archive="$2"; retrieved="$3"; shift 3
reference="${REFERENCE:-runs/stage6_kaggle_ce_union_20261107/dev_ranks.npz}"
expected=$(awk '{print $1}' "$raw/$archive.sha256")
actual=$(shasum -a 256 "$raw/$archive" | awk '{print $1}')
if [ "$expected" != "$actual" ]; then echo "archive sha256 differs: $actual, expected $expected" >&2; exit 1; fi
echo "archive sha256 matches: $actual"
if [ ! -d "$retrieved" ]; then
    mkdir -p "$retrieved"
    tar -xzf "$raw/$archive" -C "$retrieved"
fi
for pair in "$@"; do
    plan="${pair%%=*}"; output="${pair#*=}"
    PYTHONPATH=src .venv-rerank/bin/python -m reviewmatch.ce_fusion --data-dir ../project_release --baseline runs/bm25_baseline_20261028 \
        --plan "$plan" --output "$output" --tokens prepared/tokens_20261102_clean --dev-only > "$output.log" 2>&1
    PYTHONPATH=src .venv-rerank/bin/python operations/compare_dev_ranks.py --new "$output/dev_ranks.npz" --reference "$reference" \
        --u50 runs/u50_eval_validation_20261110/baseline/u50_dev.npz --slices runs/u50_error_decomposition_20261110/per_query.npz \
        --output "$output/compare_u50.json"
done
