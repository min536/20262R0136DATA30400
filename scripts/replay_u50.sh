#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  printf 'Usage: PYTHON_BIN=python3 bash scripts/replay_u50.sh DATA_DIR ASSETS_DIR NEW_OUTPUT_DIR\n' >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
if [[ "$python_bin" == */* ]]; then
  python_bin="$(cd "$(dirname "$python_bin")" && pwd)/$(basename "$python_bin")"
fi
data="$(cd "$1" && pwd)"
assets="$(cd "$2" && pwd)"
output="$("$python_bin" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$3")"
export PYTHONPATH="$root/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONHASHSEED=42
cd "$assets"

"$python_bin" - <<'PY'
from pathlib import Path
from reviewmatch.artifacts import read_json, source_fingerprint
from reviewmatch.data import sha256_file

manifest = read_json("REPLAY_MANIFEST.json")
if manifest["source_fingerprint_sha256"] != source_fingerprint()["sha256"]:
    raise SystemExit("Use the source snapshot listed in the replay manifest.")
for name, digest in manifest["files"].items():
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.is_file() or sha256_file(path) != digest:
        raise SystemExit(f"Replay input missing or changed: {name}")
print(f"Verified {len(manifest['files'])} replay input files.")
PY

"$python_bin" -m reviewmatch.ce_fusion \
  --data-dir "$data" \
  --baseline runs/bm25_baseline_20261028 \
  --plan "$root/configs/stage6_kaggle_ce_union.json" \
  --token-manifest prepared/tokens_20261102_clean/manifest.json \
  --output "$output"

"$python_bin" - "$output" <<'PY'
import sys
from pathlib import Path
from reviewmatch.artifacts import read_json, write_json
from reviewmatch.data import sha256_file

output = Path(sys.argv[1])
expected = read_json("REPLAY_MANIFEST.json")["expected"]
summary = read_json(output / "summary.json")
if summary["selected"] != expected["selected"] or summary["validation_csv_metrics"]["hits_at_10"] != expected["dev_hits_at_10"]:
    raise SystemExit("Replay did not reproduce the submitted model and DEV hits.")
observed = {name: sha256_file(output / name) for name in expected["artifact_sha256"]}
if observed != expected["artifact_sha256"]:
    raise SystemExit("Replay outputs differ from the recorded U50 artifacts.")
write_json(output / "replay_receipt.json", {"verified": True, "selected": summary["selected"],
                                            "dev_hits_at_10": expected["dev_hits_at_10"], "artifact_sha256": observed})
print(f"U50 matches all recorded artifacts. Test CSV: {output / 'test_predictions.csv'}")
PY
