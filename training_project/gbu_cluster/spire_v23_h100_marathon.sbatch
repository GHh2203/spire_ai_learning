#!/usr/bin/env bash
#SBATCH --job-name=spire-v23-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --exclude=gpuh01
#SBATCH --time=11:30:00
#SBATCH --output=logs/%x-%j.out

# 单角色或由 submit_5chars_h100_deep.sh 批量传入 CHAR_NAME / SPLITS_JSON / CKPT_PATH 提交至 NV_H100:
#   sbatch -A sci_hkzhang -p NV_H100 --gres=gpu:1 training_project/gbu_cluster/spire_v23_h100_marathon.sbatch

set -eo pipefail
source /etc/profile

CHAR_NAME="${CHAR_NAME:-DEFECT}"
CHAR_LOW="$(echo "$CHAR_NAME" | tr '[:upper:]' '[:lower:]')"
SPLITS_JSON="${SPLITS_JSON:-training_project/configs/${CHAR_LOW}_a10_210_splits.json}"
CKPT_PATH="${CKPT_PATH:-training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt}"
TARGET_EPS="${TARGET_EPS:-15000}"
MAX_TRAIN_HOURS="${MAX_TRAIN_HOURS:-8.00}"
ENVS_CNT="${ENVS_CNT:-16}"

echo "=== [GBU Cluster 2 NV_H100] Job $SLURM_JOB_ID | Character=$CHAR_NAME on $(hostname) at $(date) ==="
nvidia-smi

PYTHON_BIN="$PWD/.env-cuda/bin/python"
DOTNET_BIN="${DOTNET_BIN:-$HOME/.dotnet9/dotnet}"
HOST_DLL="${HOST_DLL:-$PWD/spire_host_linux/release/SpireHost.dll}"
GAME_DIR="${GAME_DIR:-$PWD/spire_host_linux/game}"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export DOTNET_GCHeapHardLimitPercent=12

# 9.5h 深度档: 15,000 局防泄露全新随机种子 + 主干顶层 2 层 Transformer 微解冻 + 在线 Linux fork(2) Boss-CVaR 搜索蒸馏
# + 构筑宏观步 0.018 常驻高探索熵 (不退火) + 战斗步 0.004 稳健低熵 + 终局 Val(50) & 80 局独立盲测揭盲！
"$PYTHON_BIN" -u training_project/v2_trainer/run_v23_marathon_5000.py \
    --character "$CHAR_NAME" \
    --splits "$SPLITS_JSON" \
    --checkpoint "$CKPT_PATH" \
    --target-episodes "$TARGET_EPS" \
    --max-train-hours "$MAX_TRAIN_HOURS" \
    --update-every-episodes 32 \
    --ppo-epochs 4 \
    --lr 1.6e-4 \
    --unfreeze-top-blocks 2 \
    --trunk-lr 1.0e-5 \
    --macro-ent-coef 0.018 \
    --combat-ent-coef 0.004 \
    --online-exit-distill \
    --exit-every-updates 3 \
    --exit-prefixes-per-sweep 2 \
    --envs "$ENVS_CNT" \
    --recycle-host-every 90 \
    --val-check-hours 1.6 \
    --search-workers 4 \
    --dotnet "$DOTNET_BIN" \
    --host-dll "$HOST_DLL" \
    --game-dir "$GAME_DIR" \
    --out-dir "runs/v23_h100_${CHAR_LOW}" \
    --device cuda

echo "=== [GBU Cluster 2 NV_H100] Job $SLURM_JOB_ID ($CHAR_NAME) Completed Successfully at $(date) ==="
