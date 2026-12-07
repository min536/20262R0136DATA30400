#!/usr/bin/env bash
# AWS L4 (bf16, 24GB) P3-C 12-layer RoBERTa-base Bi-Encoder runner (~15-20 min).
# Reuses the exact tokens/ and ce_inputs/ already deployed for P3-A (RoBERTa-large) — zero duplicate upload!
#
# Usage inside /home/ec2-user/SageMaker/p3a_roberta_20261201:
#   bash final_project/scripts/run_aws_p3c_biencoder.sh
set -euo pipefail

DEPLOY="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$DEPLOY"
PY="$DEPLOY/runtime/bin/python"
export PYTHONPATH="$DEPLOY/final_project/src:$DEPLOY/final_project/operations"
export HF_HOME=/home/ec2-user/SageMaker/hf
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

MODEL_DIR="$DEPLOY/model_roberta_base_staged"
if [ ! -f "$MODEL_DIR/provenance.json" ]; then
  "$PY" -m reviewmatch.token_cache stage-model --model-id FacebookAI/roberta-base --output "$MODEL_DIR"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OUT_REL="runs/aws_p3c_biencoder_20261201"
cd final_project
"$PY" operations/biencoder_p3c.py \
  --plan configs/aws_biencoder_p3c.json \
  --prepared ../ce_inputs \
  --tokens ../tokens \
  --model-dir "$MODEL_DIR" \
  --output "$OUT_REL" 2>&1 | tee ../operations/p3c_run.log

cd "$DEPLOY"
tar -czf p3c_biencoder_compact.tar.gz --exclude='*/checkpoint/state_*.pt' --exclude='*/features/*' "final_project/$OUT_REL" operations/p3c_run.log
sha256sum p3c_biencoder_compact.tar.gz > p3c_biencoder_compact.sha256
ls -lh p3c_biencoder_compact.tar.gz
cat p3c_biencoder_compact.sha256
sync

if [ -n "${AUTO_STOP:-}" ]; then
  NOTEBOOK_NAME="${NOTEBOOK_NAME:-ku-bda-85}"
  AWS_REGION="${AWS_REGION:-us-east-1}"
  sleep 15
  aws sagemaker stop-notebook-instance --notebook-instance-name "$NOTEBOOK_NAME" --region "$AWS_REGION" 2>&1 | tee -a operations/autostop_p3c.log || true
fi
