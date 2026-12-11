#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="/mnt/d/spire_ai_learning/training_project/runs/v23_marathon_5000"
mkdir -p "$RUN_DIR"
exec >> "$RUN_DIR/marathon_5000.log" 2>&1
rm -f "$RUN_DIR/marathon_5000.done" "$RUN_DIR/marathon_5000.failed"

trap 'echo "FAILED_AT_$(date)" > "$RUN_DIR/marathon_5000.failed"' ERR

pkill -9 -f SpireHost.dll || true
pkill -9 -f spire-engine || true
rm -f /tmp/spire-v22cvar-*.sock || true
sleep 1
cd /mnt/d/spire_ai_learning

echo "=== [$(date)] Launching V2.3 5000-Episode Unlimited Random-Seed Marathon + 80 Blind Test ==="
/home/gaohan/spire_venv/bin/python -u training_project/v2_trainer/run_v23_marathon_5000.py \
  --splits training_project/configs/defect_a10_210_splits.json \
  --target-episodes 5000 \
  --max-train-hours 7.90 \
  --update-every-episodes 24 \
  --ppo-epochs 4 \
  --lr 1.6e-4 \
  --envs 6 \
  --recycle-host-every 70 \
  --val-check-hours 2.0 \
  --search-workers 2 \
  --device cuda

echo "=== [$(date)] V2.3 MARATHON + 80 BLIND TEST COMPLETED SUCCESSFULLY ==="
echo "DONE_AT_$(date)" > "$RUN_DIR/marathon_5000.done"
