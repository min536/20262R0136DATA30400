#!/usr/bin/env bash
# Safe user-executed wrapper for approved API v2 full products run (241 batches, 48,200 products, Claude §40-§41).
# Usage (user sets key via read -rs in their own terminal so it stays out of shell history/logs):
#   ( read -rs "OPENAI_API_KEY?OPENAI_API_KEY: "; echo; export OPENAI_API_KEY; bash operations/run_api_products_v2_safe.sh )
# Dry-run inspection (0 API calls, no key needed, no file/ledger writes):
#   DRY_RUN=1 bash operations/run_api_products_v2_safe.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DRY_RUN="${DRY_RUN:-0}"
if [ "$DRY_RUN" != "0" ] && [ "$DRY_RUN" != "1" ]; then
  echo "ERROR: DRY_RUN must be 0 or 1 (got: $DRY_RUN)" >&2
  exit 1
fi

PLAN="experiments/api_enrichment_v2.json"
if [ -n "${PLAN_OVERRIDE:-}" ]; then
  if [ "$DRY_RUN" != "1" ]; then
    echo "ERROR: PLAN_OVERRIDE is allowed only when DRY_RUN=1." >&2
    exit 1
  fi
  PLAN="$PLAN_OVERRIDE"
fi

if [ "$DRY_RUN" = "0" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "ERROR: OPENAI_API_KEY is not set. Run without saving to shell history:" >&2
  echo '  ( read -rs "OPENAI_API_KEY?OPENAI_API_KEY: "; echo; export OPENAI_API_KEY; bash operations/run_api_products_v2_safe.sh )' >&2
  exit 1
fi

REQ="runs/api_enrichment_prep_20261206/products_v2_241/requests.jsonl"
EXPECTED_SHA="48ee054bcc57c38f2ad7d30f27c7ed052e37c8d6c9f6d72c6336e35a3f793818"
ACTUAL_SHA="$(shasum -a 256 "$REQ" | awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  echo "ERROR: products_v2_241/requests.jsonl SHA mismatch: $ACTUAL_SHA != $EXPECTED_SHA" >&2
  exit 1
fi

# Pre-flight check (0 API calls, read-only ledger, verifies all pending requests & hard_cap <= 980)
PREFLIGHT_JSON="$(PYTHONPATH=src .venv-neural/bin/python operations/api_enrichment.py send \
  --plan "$PLAN" \
  --catalog ../project_release/catalog.json \
  --baseline runs/bm25_baseline_20261028 \
  --requests "$REQ" \
  --stage products \
  --skip-completed-ok \
  --dry-run)"

read -r PENDING_COUNT LEDGER_TOTAL PROJECTED_TOTAL HARD_CAP WITHIN_HARD_CAP STAGE_USED STAGE_BUDGET WITHIN_STAGE_BUDGET FIRST_BATCH SENDING_ENABLED <<EOF
$(.venv-neural/bin/python - "$PREFLIGHT_JSON" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(
    d["pending_count"],
    d["ledger_total"],
    d["projected_total_all_pending"],
    d["hard_cap"],
    "1" if d["within_hard_cap"] else "0",
    d["stage_used"],
    d["stage_budget"],
    "1" if d["within_stage_budget"] else "0",
    d["first_pending_batch_1based"] if d["first_pending_batch_1based"] is not None else "none",
    "1" if d["sending_enabled"] else "0",
)
PY
)
EOF

if [ "$WITHIN_HARD_CAP" != "1" ]; then
  echo "ERROR: ledger ($LEDGER_TOTAL) + remaining ($PENDING_COUNT) = $PROJECTED_TOTAL exceeds hard_cap ($HARD_CAP). Refusing to send." >&2
  exit 1
fi

if [ "$WITHIN_STAGE_BUDGET" != "1" ]; then
  echo "ERROR: stage products used ($STAGE_USED) + remaining ($PENDING_COUNT) exceeds stage budget ($STAGE_BUDGET). Refusing to send." >&2
  exit 1
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "[products_v2_241] DRY_RUN=1 (0 API calls; plan and ledger untouched):"
  echo "$PREFLIGHT_JSON"
  exit 0
fi

if [ "$PENDING_COUNT" -eq 0 ]; then
  echo "[products_v2_241] All 241 batches are already recorded as completed ok in the ledger. Nothing to send."
  PYTHONPATH=src .venv-neural/bin/python operations/api_enrichment.py status --plan "$PLAN"
  exit 0
fi

if [ "$SENDING_ENABLED" = "1" ]; then
  echo "ERROR: $PLAN already has sending.enabled=true (another run may be active). Aborting." >&2
  exit 1
fi

BACKUP="$(mktemp)"
cp "$PLAN" "$BACKUP"

restore_plan() {
  if [ -n "${BACKUP:-}" ] && [ -f "$BACKUP" ]; then
    cp "$BACKUP" "$PLAN"
    rm -f "$BACKUP"
    echo "[guard] Restored $PLAN (sending.enabled=false)"
  fi
}

on_signal() {
  local sig="$1"
  echo "[guard] Caught SIG${sig} — restoring $PLAN and stopping..." >&2
  restore_plan
  exit 130
}

trap restore_plan EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM

# Temporarily enable sending ONLY for the remaining approved products calls
.venv-neural/bin/python - "$PLAN" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
obj = json.loads(p.read_text(encoding="utf-8"))
obj["sending"]["enabled"] = True
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

echo "[products_v2_241] Sending $PENDING_COUNT remaining requests starting at batch #$FIRST_BATCH (ledger $LEDGER_TOTAL -> projected $PROJECTED_TOTAL / $HARD_CAP, caffeinate -dims)..."
SEND_RC=0
caffeinate -dims env PYTHONPATH=src .venv-neural/bin/python operations/api_enrichment.py send \
  --plan "$PLAN" \
  --catalog ../project_release/catalog.json \
  --baseline runs/bm25_baseline_20261028 \
  --requests "$REQ" \
  --stage products \
  --approve "$PENDING_COUNT" \
  --skip-completed-ok || SEND_RC=$?

# Always restore plan immediately before printing status
restore_plan
trap - EXIT INT TERM

echo "[products_v2_241] Ledger status:"
PYTHONPATH=src .venv-neural/bin/python operations/api_enrichment.py status --plan "$PLAN"

if [ "$SEND_RC" -ne 0 ]; then
  echo "[products_v2_241] Stopped early (exit $SEND_RC). Re-run the same command to resume from the first non-ok batch after inspecting the failure." >&2
  exit "$SEND_RC"
fi

echo "[products_v2_241] Completed all pending requests cleanly."
