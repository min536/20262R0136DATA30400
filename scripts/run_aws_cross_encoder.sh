#!/usr/bin/env bash
# Cross-encoder run on the course SageMaker notebook (conda_pytorch kernel's python as BASE_PYTHON).
# Run from anywhere inside the unpacked deploy folder:
#   bash final_project/scripts/run_aws_cross_encoder.sh BASE_PYTHON AWS_INPUTS_DIR
# AWS_INPUTS_DIR holds tokens/ and model/ from the verified November 5 private input bundle
# (aws_inputs/ of the earlier core deploy). Every input is checked by SHA-256 before training.
# After a session-reserve pause (exit 75) rerun with NEW_SESSION=1 to resume from the checkpoint.
set -euo pipefail
DEPLOY="$(cd "$(dirname "$0")/../.." && pwd)"
BASE_PYTHON="$1"
INPUTS="$(cd "$2" && pwd)"
cd "$DEPLOY"
mkdir -p operations
[ -d runtime ] || "$BASE_PYTHON" -m venv --system-site-packages runtime
PY="$DEPLOY/runtime/bin/python"
"$PY" -m pip install --disable-pip-version-check numpy==2.2.6 scipy==1.15.3 transformers==4.51.3 tokenizers==0.21.4 huggingface-hub==0.36.2 safetensors==0.8.0 > operations/install.log 2>&1
export PYTHONPATH="$DEPLOY/final_project/src"
export HF_HOME=/home/ec2-user/SageMaker/hf
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd final_project
"$PY" scripts/preflight_aws.py --require-cuda --output ../operations/preflight.json > ../operations/preflight.log
"$PY" -m pip freeze > ../operations/pip_freeze.txt
COMMON=(--prepared ../ce_inputs --tokens "$INPUTS/tokens" --model-dir "$INPUTS/model")
"$PY" -m reviewmatch.ce_queue "${COMMON[@]}" --output runs/ce_gpu_smoke --smoke 8 > ../operations/ce_smoke.log 2>&1
set +e
"$PY" -m reviewmatch.ce_queue "${COMMON[@]}" --output runs/aws_ce_20261105 ${NEW_SESSION:+--new-session} > ../operations/ce_core.log 2>&1
CODE=$?
set -e
printf '%s\n' "$CODE" > ../operations/ce_exit_code.txt
if [ "$CODE" = 0 ]; then
  cd "$DEPLOY"
  tar -czf aws_ce_results_small_20261105.tar.gz --exclude='*/checkpoint' final_project/runs/aws_ce_20261105 final_project/runs/ce_gpu_smoke operations
  sha256sum aws_ce_results_small_20261105.tar.gz > aws_ce_results_small_20261105.sha256
  cat aws_ce_results_small_20261105.sha256
fi
exit "$CODE"
