#!/usr/bin/env bash
# 一键准备隔离版多座宿主 spire_host_coop_linux 并在 NV_H100 并行提交 8 张 H100 分布式 30,000 局 Co-op Router 训练作业
source /etc/profile
set -euo pipefail
export PATH="/opt/gridview/slurm/bin:$PATH"

ACCOUNT="${SLURM_ACCOUNT:-sci_hkzhang}"
PARTITION="${SLURM_PARTITION:-NV_H100}"
SBATCH_FILE="training_project/gbu_cluster/spire_coop_router_8gpu.sbatch"
WORLD_SIZE="${WORLD_SIZE:-8}"
RDV_TAG="coop8gpu_$(date +%Y%m%d_%H%M%S)"

mkdir -p logs runs/coop_router_8gpu_30k training_project/results_h100

echo "=== [Step 1] Preparing Isolated Multi-Seat Host (spire_host_coop_linux) Without Touching Active 1P Jobs ==="
if [ ! -d "spire_host_coop_linux/release" ]; then
    mkdir -p spire_host_coop_linux
    cp -a spire_host_linux/release spire_host_coop_linux/release
fi
if [ ! -e "spire_host_coop_linux/game" ]; then
    ln -s "$PWD/spire_host_linux/game" spire_host_coop_linux/game
fi
ls -lh spire_host_coop_linux/release/SpireHost.dll

echo "=== [Step 2] Verifying All 5 Official Specialist Checkpoints & Zero-Leakage Co-op Splits ==="
for ck in \
    "training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt" \
    "training_project/checkpoints/IRONCLAD-s49r4-h18-v97070-ema.pt" \
    "training_project/checkpoints/SILENT-s59r4-h18-v244774-ema.pt" \
    "training_project/checkpoints/REGENT-s58r4-h15-v64618-ema.pt" \
    "training_project/checkpoints/NECROBINDER-s50r4-h12-v107696-ema.pt"; do
    if [ ! -f "$ck" ]; then
        echo "[ERROR] Missing specialist checkpoint: $ck" >&2
        exit 1
    fi
    echo "  [OK] $ck"
done

if [ ! -f "training_project/configs/coop_234p_a10_splits.json" ]; then
    "$PWD/.env-cuda/bin/python" training_project/coop_trainer/build_coop_dataset_splits.py
fi
echo "  [OK] training_project/configs/coop_234p_a10_splits.json"

echo "=== [Step 3] Submitting ${WORLD_SIZE} Parallel NVIDIA H100 80GB Jobs (Rendezvous Tag=${RDV_TAG}) ==="
SUBMITTED_JOBS=()
for ((r=0; r<WORLD_SIZE; r++)); do
    jname="coop-r${r}"
    jid="$(sbatch --parsable \
        -A "$ACCOUNT" \
        -p "$PARTITION" \
        --gres=gpu:1 \
        --job-name="$jname" \
        --export="ALL,WORLD_SIZE=${WORLD_SIZE},RANK=${r},COOP_RDV_TAG=${RDV_TAG}" \
        "$SBATCH_FILE")"
    echo "  [SUBMITTED] Rank ${r}/${WORLD_SIZE} -> Slurm JobID=${jid} (log=logs/${jname}-${jid}.out)"
    SUBMITTED_JOBS+=("rank${r}:${jid}")
done

printf '%s\n' "${SUBMITTED_JOBS[@]}" > runs/coop_router_8gpu_30k/active_8gpu_jobs.txt
echo "RDV_TAG=${RDV_TAG}" >> runs/coop_router_8gpu_30k/active_8gpu_jobs.txt
sleep 3
echo "=== [Live Slurm Queue Snapshot] ==="
squeue -u "$USER" -o "%.10i %.12P %.16j %.8T %.10M %.6D %R"
