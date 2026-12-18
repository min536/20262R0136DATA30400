#!/usr/bin/env bash
# Rebuild the best Kaggle submission (public 0.87994, SHA-256 1aef91f4...) on CPU. Does not submit.
#
#   bash scripts/reproduce_final.sh runs/NEW_OUTPUT_DIR
#
# Stage 1 refits ranker C from archived model scores (about 3 minutes).
# Stage 2 mixes rankers C and E, adds neighbor-review evidence, post-processes and writes the CSV (about 7 minutes).
# Set SKIP_RANKER_C=1 to start stage 2 from the archived ranker C scores.
# Both stages read archived artifacts under runs/ and prepared/ (not in Git); see README.md.
set -euo pipefail

OUT="${1:?usage: bash scripts/reproduce_final.sh NEW_OUTPUT_DIR}"
PY="${PYTHON_BIN:-.venv-rerank/bin/python}"
EXTRA50="${P3B_EXTRA50_TEST:-runs/p3b_x50_test_kaggle_20261218_LSryd0/test_extra50_scores_19858x50.npy}"

if [ -e "$OUT" ]; then
  echo "output folder already exists: $OUT" >&2
  exit 1
fi
mkdir -p "$OUT"

if [ "${SKIP_RANKER_C:-0}" = "1" ]; then
  "$PY" operations/ceiling/reproduce_final.py --out "$OUT/final_run"
else
  "$PY" operations/build_ranker_c_p3bx50.py --p3b-extra50-test "$EXTRA50" --out "$OUT/ranker_c"
  "$PY" operations/ceiling/reproduce_final.py --out "$OUT/final_run" --ranker-c "$OUT/ranker_c/ranker_scores.npz"
fi
echo "CSV: $OUT/final_run/final/2024320196_final.csv"
