#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="/mnt/d/spire_ai_learning/training_project/runs"
mkdir -p "$RUN_DIR"
exec > "$RUN_DIR/pipeline_v23.log" 2>&1
rm -f "$RUN_DIR/pipeline_v23.done" "$RUN_DIR/pipeline_v23.failed"

trap 'echo "FAILED_AT_$(date)" > "$RUN_DIR/pipeline_v23.failed"' ERR

pkill -9 -f SpireHost.dll || true
pkill -9 -f spire-engine || true
rm -f /tmp/spire-v22cvar-*.sock || true
sleep 1
cd /mnt/d/spire_ai_learning

echo "=== [V2.3] Starting Full 5-Item Macro-Shaped Zero-Leakage 210-Seed Pipeline ==="
/home/gaohan/spire_venv/bin/python -u training_project/v2_trainer/run_v23_strict_210_pipeline.py \
  --splits training_project/configs/defect_a10_210_splits.json \
  --envs 7 --search-workers 2 --device cuda

echo "=== [V2.3] ALL STAGES COMPLETED SUCCESSFULLY ==="
echo "DONE_AT_$(date)" > "$RUN_DIR/pipeline_v23.done"
