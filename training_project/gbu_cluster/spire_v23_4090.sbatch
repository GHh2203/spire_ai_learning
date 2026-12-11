#!/usr/bin/env bash
#SBATCH --job-name=spire-v23-4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# 提交方式 (在集群 1 项目根目录执行):
#   sbatch --test-only -A sci_hkzhang -p NV_RTX4090 --gres=gpu:1 training_project/gbu_cluster/spire_v23_4090.sbatch
#   sbatch --parsable  -A sci_hkzhang -p NV_RTX4090 --gres=gpu:1 training_project/gbu_cluster/spire_v23_4090.sbatch

set -eo pipefail
source /etc/profile

echo "=== [GBU Cluster 1 NV_RTX4090] Job $SLURM_JOB_ID on $(hostname) at $(date) ==="
nvidia-smi

PYTHON_BIN="$PWD/.env-cuda/bin/python"
DOTNET_BIN="${DOTNET_BIN:-$HOME/.dotnet9/dotnet}"
HOST_DLL="${HOST_DLL:-$PWD/spire_host_linux/release/SpireHost.dll}"
GAME_DIR="${GAME_DIR:-$PWD/spire_host_linux/game}"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

"$PYTHON_BIN" -u training_project/v2_trainer/run_v23_marathon_5000.py \
    --splits training_project/configs/defect_a10_210_splits.json \
    --checkpoint training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt \
    --target-episodes 5000 \
    --max-train-hours 9.50 \
    --update-every-episodes 28 \
    --ppo-epochs 4 \
    --lr 1.6e-4 \
    --envs 18 \
    --recycle-host-every 100 \
    --val-check-hours 1.5 \
    --search-workers 4 \
    --dotnet "$DOTNET_BIN" \
    --host-dll "$HOST_DLL" \
    --game-dir "$GAME_DIR" \
    --out-dir "runs/v23_4090_${SLURM_JOB_ID}" \
    --device cuda

echo "=== [GBU Cluster 1 NV_RTX4090] Job $SLURM_JOB_ID Completed Successfully at $(date) ==="
