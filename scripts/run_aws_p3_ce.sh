#!/usr/bin/env bash
# Generic AWS L4 (bf16, 24GB) cross-encoder runner for P3-A (RoBERTa-large) and P3-B (DeBERTa-v3-large).
#
# Usage inside unpacked deploy folder on SageMaker (/home/ec2-user/SageMaker/<deploy>):
#   1) 2-minute CUDA smoke (verify L4 pairs/s, VRAM, microbatch, zero OOM):
#      SMOKE_ROWS=64 bash final_project/scripts/run_aws_p3_ce.sh BASE_PYTHON configs/aws_ce_p3a_roberta_large.json runs/aws_p3a_roberta_20261201
#   2) Full train + DEV full-150 (--dev-only):
#      DEV_ONLY=1 bash final_project/scripts/run_aws_p3_ce.sh BASE_PYTHON configs/aws_ce_p3a_roberta_large.json runs/aws_p3a_roberta_20261201
#   3) Resume or score Test full-150 after DEV gate passes:
#      NEW_SESSION=1 bash final_project/scripts/run_aws_p3_ce.sh BASE_PYTHON configs/aws_ce_p3a_roberta_large.json runs/aws_p3a_roberta_20261201
#
# IMPORTANT: ku-bda-autostop stops the notebook after 60 min of idle Jupyter kernels/terminals.
# Run this script directly inside an open Jupyter Terminal (not detached with closed terminal) so activity stays live.
set -euo pipefail

DEPLOY="$(cd "$(dirname "$0")/../.." && pwd)"
BASE_PYTHON="$1"
PLAN_REL="$2"
OUT_REL="$3"
cd "$DEPLOY"
mkdir -p operations
rm -f operations/DONE operations/ce_exit_code.txt operations/preflight.json

stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$DEPLOY/operations/stage.txt"; }
stage "preflight_disk"
df -h /home/ec2-user/SageMaker "$DEPLOY" | tee operations/disk_before.txt

# Warm local token & input arrays into OS page cache while venv/model stage
( find tokens ce_inputs -type f -exec cat {} + > /dev/null ) &
WARM=$!

[ -d runtime ] || "$BASE_PYTHON" -m venv --system-site-packages runtime
PY="$DEPLOY/runtime/bin/python"

MODEL_ID="$("$PY" -c "import json; print(json.load(open('final_project/$PLAN_REL'))['model_id'])")"
EXTRA_PKGS=""
if [[ "$MODEL_ID" == *deberta* || "$MODEL_ID" == *xlm* ]]; then
  EXTRA_PKGS="sentencepiece protobuf"
fi

stage "install_deps"
"$PY" -m pip install --disable-pip-version-check \
  numpy==2.2.6 scipy==1.15.3 transformers==4.51.3 tokenizers==0.21.4 huggingface-hub==0.36.2 safetensors==0.8.0 $EXTRA_PKGS \
  > operations/install.log 2>&1
if [[ "$MODEL_ID" == *deberta* || "$MODEL_ID" == *xlm* ]]; then
  "$PY" -m pip install --disable-pip-version-check --upgrade --ignore-installed --no-deps protobuf >> operations/install.log 2>&1
fi

export PYTHONPATH="$DEPLOY/final_project/src"
export HF_HOME=/home/ec2-user/SageMaker/hf
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

MODEL_DIR="$DEPLOY/model_staged"
if [ ! -f "$MODEL_DIR/provenance.json" ]; then
  stage "stage_model ($MODEL_ID)"
  "$PY" -m reviewmatch.token_cache stage-model --model-id "$MODEL_ID" --output "$MODEL_DIR" | tee operations/stage_model.log
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd final_project
"$PY" scripts/preflight_aws.py --require-cuda --output ../operations/preflight.json | tee ../operations/preflight.log
"$PY" -m pip freeze > ../operations/pip_freeze.txt
wait "$WARM" || true

EXTRA_FLAGS=()
[ -n "${NEW_SESSION:-}" ] && EXTRA_FLAGS+=(--new-session)
[ -n "${DEV_ONLY:-}" ] && EXTRA_FLAGS+=(--dev-only)
[ -n "${TRAIN_ONLY:-}" ] && EXTRA_FLAGS+=(--train-only)
[ -n "${SMOKE_ROWS:-}" ] && EXTRA_FLAGS+=(--smoke "$SMOKE_ROWS")
[ -n "${CHECKPOINT_ROOT:-}" ] && EXTRA_FLAGS+=(--checkpoint-root "$CHECKPOINT_ROOT")

stage "queue_run (${PLAN_REL})"
set +e
"$PY" -m reviewmatch.ce_queue \
  --plan "$PLAN_REL" \
  --prepared ../ce_inputs \
  --tokens ../tokens \
  --model-dir "$MODEL_DIR" \
  --output "$OUT_REL" \
  "${EXTRA_FLAGS[@]}" 2>&1 | tee ../operations/ce_run.log
CODE=${PIPESTATUS[0]}
set -e

cd "$DEPLOY"
printf '%s\n' "$CODE" > operations/ce_exit_code.txt
df -h /home/ec2-user/SageMaker "$DEPLOY" | tee operations/disk_after.txt

if [ "$CODE" = 0 ] && [ -z "${SMOKE_ROWS:-}" ]; then
  stage "package_compact_results"
  TAG="$(basename "$OUT_REL")_$(date -u +%Y%m%d_%H%M)"
  # Exclude full AdamW optimizer state_*.pt (~5.5-7GB); keep weights_only.pt (~710-870MB) + DEV/test scores + receipts!
  tar -czf "${TAG}_compact.tar.gz" --exclude='*/checkpoint/state_*.pt' "final_project/$OUT_REL" operations
  sha256sum "${TAG}_compact.tar.gz" > "${TAG}_compact.sha256"
  ls -lh "${TAG}_compact.tar.gz"
  cat "${TAG}_compact.sha256"
fi

stage "exit $CODE"
touch operations/DONE
sync

if [ -n "${AUTO_STOP:-}" ] && [ -z "${SMOKE_ROWS:-}" ]; then
  NOTEBOOK_NAME="${NOTEBOOK_NAME:-ku-bda-85}"
  AWS_REGION="${AWS_REGION:-us-east-1}"
  stage "auto_stop ($NOTEBOOK_NAME in $AWS_REGION)"
  sleep 15
  aws sagemaker stop-notebook-instance --notebook-instance-name "$NOTEBOOK_NAME" --region "$AWS_REGION" 2>&1 | tee -a operations/autostop.log || true
fi
exit "$CODE"
