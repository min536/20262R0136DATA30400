#!/usr/bin/env bash
# Safe user-executed wrapper for approved API pilot 12 calls (Claude §32 item 2).
# Usage (user sets key via read -rs in their own terminal so it stays out of shell history/logs):
#   ( read -rs "OPENAI_API_KEY?OPENAI_API_KEY: "; echo; export OPENAI_API_KEY; bash operations/run_api_pilot12_safe.sh )
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "ERROR: OPENAI_API_KEY is not set. Run without saving to shell history:" >&2
  echo '  ( read -rs "OPENAI_API_KEY?OPENAI_API_KEY: "; echo; export OPENAI_API_KEY; bash operations/run_api_pilot12_safe.sh )' >&2
  exit 1
fi

REQ="runs/api_enrichment_prep_20261206/pilot_12/requests.jsonl"
EXPECTED_SHA="1e912eb50aeefe65bc529663d96a860c97d4827ac04c32d383ccf0bc07137f0b"
ACTUAL_SHA="$(shasum -a 256 "$REQ" | awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  echo "ERROR: pilot_12/requests.jsonl SHA mismatch: $ACTUAL_SHA != $EXPECTED_SHA" >&2
  exit 1
fi

PLAN="experiments/api_enrichment.json"
BACKUP="$(mktemp)"
cp "$PLAN" "$BACKUP"

restore_plan() {
  cp "$BACKUP" "$PLAN"
  rm -f "$BACKUP"
  echo "[guard] Restored $PLAN (sending.enabled=false)"
}
trap restore_plan EXIT

# Temporarily enable sending ONLY for the 12 approved pilot calls
.venv-neural/bin/python -c '
import json
from pathlib import Path
p = Path("experiments/api_enrichment.json")
obj = json.loads(p.read_text(encoding="utf-8"))
obj["sending"]["enabled"] = True
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
'

echo "[pilot12] Sending 12 approved requests (gpt-4o-mini-2024-07-18, stage=pilot, approve=12)..."
PYTHONPATH=src .venv-neural/bin/python operations/api_enrichment.py send \
  --plan "$PLAN" \
  --catalog ../project_release/catalog.json \
  --baseline runs/bm25_baseline_20261028 \
  --requests "$REQ" \
  --stage pilot \
  --approve 12

# Explicitly restore before reporting status so status reflects sending_enabled=false
restore_plan
trap - EXIT

echo "[pilot12] Ledger status:"
PYTHONPATH=src .venv-neural/bin/python operations/api_enrichment.py status --plan "$PLAN"

echo "[pilot12] Aggregate summary:"
PYTHONPATH=src .venv-neural/bin/python operations/summarize_api_pilot12.py
