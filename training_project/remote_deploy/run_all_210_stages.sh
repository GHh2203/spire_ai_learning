#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="/mnt/d/spire_ai_learning/training_project/runs"
mkdir -p "$RUN_DIR"
exec > "$RUN_DIR/pipeline_210.log" 2>&1
rm -f "$RUN_DIR/pipeline_300.done" "$RUN_DIR/pipeline_300.failed"

trap 'echo "FAILED_AT_$(date)" > "$RUN_DIR/pipeline_300.failed"' ERR

pkill -9 -f SpireHost.dll || true
pkill -9 -f spire-engine || true
sleep 1
cd /mnt/d/spire_ai_learning

echo "=== [1/3] Stage 1: 80 Train Seeds + 16 On-Policy Replay RL (7 Native Hosts, Single-Pass Fast Batch) ==="
/home/gaohan/spire_venv/bin/python -u training_project/v2_trainer/stage1_train200_v22.py \
  --splits training_project/configs/defect_a10_210_splits.json \
  --envs 7 --replay-episodes 16 --device cuda

echo "=== [2/3] Stage 2: 50 Val Seeds Hyperparameter & Checkpoint Selection ==="
pkill -9 -f SpireHost.dll || true
pkill -9 -f spire-engine || true
sleep 1
/home/gaohan/spire_venv/bin/python -u training_project/v2_trainer/stage2_val100_select.py \
  --splits training_project/configs/defect_a10_210_splits.json \
  --envs 7 --search-workers 2 --device cuda

echo "=== [3/3] Stage 3: 80 Locked Blind Test Seeds Final Showdown ==="
pkill -9 -f SpireHost.dll || true
pkill -9 -f spire-engine || true
sleep 1
/home/gaohan/spire_venv/bin/python -u training_project/v2_trainer/stage3_test200_blind_showdown.py \
  --splits training_project/configs/defect_a10_210_splits.json \
  --envs 7 --search-workers 2 --device cuda

echo "=== ALL 3 STAGES (210 DISJOINT SEEDS) COMPLETED SUCCESSFULLY ==="
echo "DONE_AT_$(date)" > "$RUN_DIR/pipeline_300.done"
