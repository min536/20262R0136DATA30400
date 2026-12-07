#!/usr/bin/env bash
# Single-command AWS launcher for P3-B 4k full-DEV continuation (DO NOT run without explicit user approval).
# Usage on SageMaker ku-bda-85 after uploading deploy_aws_p3b_4k_overlay_20261206.zip to ~/SageMaker/:
#   cd ~/SageMaker && rm -rf p3b_deberta_4k_20261206 && mkdir -p p3b_deberta_4k_20261206 && unzip -qo deploy_aws_p3b_4k_overlay_20261206.zip -d p3b_deberta_4k_20261206 && bash p3b_deberta_4k_20261206/final_project/scripts/launch_aws_p3b_4k_remote.sh
set -euo pipefail

SM_ROOT="/home/ec2-user/SageMaker"
WORK="$SM_ROOT/p3b_deberta_4k_20261206"
BASE="$SM_ROOT/p3b_deberta_20261201"
PROJ="$WORK/final_project"
OUT_REL="runs/aws_p3b_4k_20261206"
OUT="$PROJ/$OUT_REL"
PLAN_REL="configs/aws_ce_p3b_deberta_4k.json"
CFG="$PROJ/$PLAN_REL"
CKPT_ROOT="$BASE/final_project/runs/aws_p3b_deberta_20261202"
PARENT_GLOB="$CKPT_ROOT/results/p3b_deberta_v3_large_q256/checkpoint/state_00002000_*.pt"

echo "[4k-launch] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
test -f "$PROJ/pyproject.toml" || { echo "FATAL: missing $PROJ/pyproject.toml" >&2; exit 1; }
test -f "$PROJ/scripts/preflight_aws.py" || { echo "FATAL: missing $PROJ/scripts/preflight_aws.py" >&2; exit 1; }
test -f "$CFG" || { echo "FATAL: missing $CFG" >&2; exit 1; }
test -f "$WORK/ce_inputs/preparation_manifest.json" || { echo "FATAL: missing $WORK/ce_inputs/preparation_manifest.json" >&2; exit 1; }
ls -lh $PARENT_GLOB || { echo "FATAL: missing P3-B parent state_00002000" >&2; exit 1; }

# Zero-copy symlinks to existing P3-B token cache, staged DeBERTa weights, and Python runtime
ln -sfn "$BASE/tokens" "$WORK/tokens"
ln -sfn "$BASE/model_staged" "$WORK/model_staged"
ln -sfn "$BASE/runtime" "$WORK/runtime"

echo "[4k-launch] Config SHA256: $(sha256sum "$CFG")"
echo "[4k-launch] Disk before launch:"
df -h "$SM_ROOT"

# Background VRAM telemetry (30s interval)
VRAM_CSV="$SM_ROOT/p3b_4k_vram_20261206.csv"
rm -f "$VRAM_CSV"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 30 > "$VRAM_CSV" 2>&1 &
VRAM_PID=$!
cleanup_vram() { kill "$VRAM_PID" 2>/dev/null || true; }
trap cleanup_vram EXIT

cd "$WORK"
set +e
DEV_ONLY=1 CHECKPOINT_ROOT="$CKPT_ROOT" \
  bash final_project/scripts/run_aws_p3_ce.sh \
    /home/ec2-user/anaconda3/envs/pytorch_p310/bin/python \
    "$PLAN_REL" \
    "$OUT_REL" \
    2>&1 | tee "$SM_ROOT/p3b_4k_live.log"
CODE=${PIPESTATUS[0]}
set -e

cleanup_vram
trap - EXIT

SUMMARY="$SM_ROOT/p3b_4k_summary_20261206.txt"
TRIAL_DIR="$OUT/results/p3b_deberta_v3_large_4k_q256"
W_FILE="$TRIAL_DIR/checkpoint/weights_only.pt"

{
  echo "END_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "EXIT_CODE=$CODE"
  echo "=== DF ==="
  df -h "$SM_ROOT"
  echo "=== RESULT FILES ==="
  find "$OUT" -maxdepth 4 -ls 2>/dev/null || true
  echo "=== WEIGHTS_ONLY SHA ==="
  if [ -f "$W_FILE" ]; then
    sha256sum "$W_FILE"
    ln -f "$W_FILE" "$SM_ROOT/p3b_4k_weights_only.pt"
    ls -lh "$SM_ROOT/p3b_4k_weights_only.pt"
  else
    echo "MISSING_WEIGHTS_ONLY"
  fi
  echo "=== COMPACT TAR ==="
  ls -lh "$WORK"/aws_p3b_4k_*_compact.tar.gz 2>/dev/null || true
  cat "$WORK"/aws_p3b_4k_*_compact.sha256 2>/dev/null || true
  echo "=== DEV MANIFEST ==="
  cat "$TRIAL_DIR/dev/manifest.json" 2>/dev/null || true
  echo ""
  echo "=== STATUS ==="
  cat "$OUT/status.json" 2>/dev/null || true
  echo ""
} > "$SUMMARY" 2>&1

# Lightweight tarball (<1 MB) for instant receipt/probe retrieval
tar -czf "$SM_ROOT/p3b_4k_lite_20261206.tar.gz" -C "$WORK" \
  --exclude='*.pt' --exclude='*.bin' --exclude='*.safetensors' \
  "final_project/$OUT_REL" operations 2>/dev/null || true
echo "LITE_READY=$(ls -lh "$SM_ROOT/p3b_4k_lite_20261206.tar.gz" 2>&1)" >> "$SUMMARY"

# Guarded auto-stop on normal exit (0) or reserve pause (75): 300s window to pull files or touch /tmp/no_autostop
if [ "$CODE" -eq 0 ] || [ "$CODE" -eq 75 ]; then
  echo "[4k-launch] Exit $CODE; waiting 300s before auto-stop (touch /tmp/no_autostop to hold during download)..."
  sleep 300
  if [ ! -f /tmp/no_autostop ]; then
    aws sagemaker stop-notebook-instance --notebook-instance-name ku-bda-85 --region us-east-1 || true
  fi
fi
exit "$CODE"
