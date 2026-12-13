#!/usr/bin/env bash
#SBATCH --job-name=coop-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --exclude=gpuh01
#SBATCH --time=96:00:00
#SBATCH --output=logs/%x-%j.out

# 8 张 NVIDIA H100 80GB 同步 DDP 训练 30,000 局 2~4 人 Co-op Router MoE (每隔 1.0 小时自动分布式 96 局验收):
#   bash training_project/gbu_cluster/submit_coop_8gpu_30k.sh

set -eo pipefail
source /etc/profile

WORLD_SIZE="${WORLD_SIZE:-8}"
RANK="${RANK:-0}"
TARGET_EPS="${TARGET_EPS:-7000}"
MAX_TRAIN_HOURS="${MAX_TRAIN_HOURS:-90.0}"
ENVS_PER_GPU="${ENVS_PER_GPU:-64}"
EPS_PER_RANK_UPDATE="${EPS_PER_RANK_UPDATE:-24}"
OUT_DIR="${OUT_DIR:-runs/coop_router_8gpu_30k}"

echo "=== [GBU Cluster 2 NV_H100] Co-op 8-GPU DDP | Job=${SLURM_JOB_ID} Rank=${RANK}/${WORLD_SIZE} Tag=${COOP_RDV_TAG:-local} on $(hostname) at $(date) ==="
nvidia-smi

PYTHON_BIN="$PWD/.env-cuda/bin/python"
DOTNET_BIN="${DOTNET_BIN:-$HOME/.dotnet9/dotnet}"
HOST_DLL="${HOST_DLL:-$PWD/spire_host_coop_linux/release/SpireHost.dll}"
GAME_DIR="${GAME_DIR:-$PWD/spire_host_coop_linux/game}"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="^lo,docker"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

"$PYTHON_BIN" -u training_project/coop_trainer/run_coop_router_8gpu_marathon.py \
    --splits "training_project/configs/coop_234p_a10_splits.json" \
    --ckpt-dir "training_project/checkpoints" \
    --target-episodes "$TARGET_EPS" \
    --max-train-hours "$MAX_TRAIN_HOURS" \
    --episodes-per-rank-update "$EPS_PER_RANK_UPDATE" \
    --ppo-epochs 4 \
    --minibatch-size 256 \
    --lr 5e-5 \
    --action-alpha 0.45 \
    --combat-temp 0.25 \
    --macro-temp 0.40 \
    --envs "$ENVS_PER_GPU" \
    --recycle-host-every 75 \
    --val-check-hours 3.0 \
    --max-async-eval-gpus 1 \
    --world-size "$WORLD_SIZE" \
    --rank "$RANK" \
    --dotnet "$DOTNET_BIN" \
    --host-dll "$HOST_DLL" \
    --game-dir "$GAME_DIR" \
    --out-dir "$OUT_DIR" \
    --elastic-pool \
    --device cuda

echo "=== [GBU Cluster 2 NV_H100] Co-op Rank ${RANK}/${WORLD_SIZE} Completed Successfully at $(date) ==="
