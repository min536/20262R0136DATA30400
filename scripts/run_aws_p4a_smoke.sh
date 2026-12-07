#!/usr/bin/env bash
# AWS L4 64-query smoke runner for P4-A ELECTRA-large:
#  1) First inspects AWS EBS for existing P3-B state_00002000_*.pt (READ-ONLY; NEVER deletes!)
#  2) Stages pinned google/electra-large-discriminator revision
#  3) Runs 64-query smoke for BOTH gradient_checkpointing=True and False
#  4) Packs smoke_report.json + operations logs; optionally auto-stops ku-bda-85 when AUTO_STOP=1
set -euo pipefail

DEPLOY="$(cd "$(dirname "$0")/../.." && pwd)"
BASE_PYTHON="$1"
PLAN_REL="${2:-configs/aws_ce_p4a_electra_large.json}"
OUT_REL="${3:-runs/aws_p4a_electra_smoke_20261205}"
cd "$DEPLOY"
mkdir -p operations
rm -f operations/DONE operations/smoke_exit_code.txt

stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$DEPLOY/operations/stage.txt"; }
stage "preflight_disk_and_p3b_ckpt_check"
df -h /home/ec2-user/SageMaker "$DEPLOY" | tee operations/disk_before.txt

# Read-only preservation audit of P3-B state_00002000_*.pt on AWS EBS (§8.1 rule 5 — NEVER DELETE)
{
  echo "=== P3-B checkpoint audit (read-only) ==="
  find /home/ec2-user/SageMaker -maxdepth 7 -name 'state_00002000_*.pt' -ls 2>/dev/null || true
  while IFS= read -r ckpt; do
    [ -n "$ckpt" ] && sha256sum "$ckpt"
  done < <(find /home/ec2-user/SageMaker -maxdepth 7 -name 'state_00002000_*.pt' 2>/dev/null || true)
} | tee operations/p3b_ckpt_audit.txt

[ -d runtime ] || "$BASE_PYTHON" -m venv --system-site-packages runtime
PY="$DEPLOY/runtime/bin/python"

stage "install_deps"
"$PY" -m pip install --disable-pip-version-check \
  numpy==2.2.6 scipy==1.15.3 transformers==4.51.3 tokenizers==0.21.4 huggingface-hub==0.36.2 safetensors==0.8.0 \
  > operations/install.log 2>&1

export PYTHONPATH="$DEPLOY/final_project/src"
export HF_HOME=/home/ec2-user/SageMaker/hf
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

MODEL_ID="$("$PY" -c "import json; print(json.load(open('final_project/$PLAN_REL'))['model_id'])")"
MODEL_DIR="$DEPLOY/model_staged"
if [ ! -f "$MODEL_DIR/provenance.json" ]; then
  stage "stage_model ($MODEL_ID)"
  "$PY" -m reviewmatch.token_cache stage-model --model-id "$MODEL_ID" --output "$MODEL_DIR" | tee operations/stage_model.log
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd final_project
"$PY" scripts/preflight_aws.py --require-cuda --output ../operations/preflight.json | tee ../operations/preflight.log

stage "smoke_64_gc_true_and_false"
set +e
"$PY" scripts/smoke_aws_p4a_electra.py \
  --plan "$PLAN_REL" \
  --prepared ../ce_inputs \
  --tokens ../tokens \
  --model-dir "$MODEL_DIR" \
  --output "$OUT_REL" \
  --smoke-rows 64 2>&1 | tee ../operations/smoke_run.log
CODE=${PIPESTATUS[0]}
set -e

cd "$DEPLOY"
printf '%s\n' "$CODE" > operations/smoke_exit_code.txt
df -h /home/ec2-user/SageMaker "$DEPLOY" | tee operations/disk_after.txt
stage "exit $CODE"
touch operations/DONE
sync

if [ -n "${AUTO_STOP:-}" ]; then
  NOTEBOOK_NAME="${NOTEBOOK_NAME:-ku-bda-85}"
  AWS_REGION="${AWS_REGION:-us-east-1}"
  stage "auto_stop ($NOTEBOOK_NAME in $AWS_REGION)"
  sleep 10
  aws sagemaker stop-notebook-instance --notebook-instance-name "$NOTEBOOK_NAME" --region "$AWS_REGION" 2>&1 | tee -a operations/autostop.log || true
fi
exit "$CODE"
