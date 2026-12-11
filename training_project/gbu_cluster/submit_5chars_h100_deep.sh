#!/usr/bin/env bash
# 一键在 GBU 集群 2 (NV_H100) 并行提交全部 5 个官方角色的 9.5h 深度档 (15,000 局 + 高层解冻 + 在线 Boss-CVaR 搜索蒸馏) H100 作业
source /etc/profile
set -euo pipefail
export PATH="/opt/gridview/slurm/bin:$PATH"

ACCOUNT="${SLURM_ACCOUNT:-sci_hkzhang}"
PARTITION="${SLURM_PARTITION:-NV_H100}"
SBATCH_FILE="training_project/gbu_cluster/spire_v23_h100_marathon.sbatch"

mkdir -p logs runs training_project/results_h100

declare -a CHARS=("DEFECT" "IRONCLAD" "SILENT" "REGENT" "NECROBINDER")
declare -a CKPTS=(
    "training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt"
    "training_project/checkpoints/IRONCLAD-s49r4-h18-v97070-ema.pt"
    "training_project/checkpoints/SILENT-s59r4-h18-v244774-ema.pt"
    "training_project/checkpoints/REGENT-s58r4-h15-v64618-ema.pt"
    "training_project/checkpoints/NECROBINDER-s50r4-h12-v107696-ema.pt"
)

echo "=== [Preflight] Checking 5-Character Official v2.2 Checkpoints & 210-Seed Zero-Leakage Splits ==="
for i in "${!CHARS[@]}"; do
    ch="${CHARS[$i]}"
    ck="${CKPTS[$i]}"
    low="$(echo "$ch" | tr '[:upper:]' '[:lower:]')"
    sp="training_project/configs/${low}_a10_210_splits.json"
    if [ ! -f "$ck" ]; then
        echo "[ERROR] Missing checkpoint: $ck" >&2
        exit 1
    fi
    if [ ! -f "$sp" ]; then
        echo "[ERROR] Missing splits config: $sp" >&2
        exit 1
    fi
    echo "  [OK] $ch -> $ck ($(du -h "$ck" | cut -f1)) | $sp"
done

echo "=== [Submitting 5 Parallel NVIDIA H100 80GB Jobs on $PARTITION (-A $ACCOUNT)] ==="
SUBMITTED_JOBS=()
for i in "${!CHARS[@]}"; do
    ch="${CHARS[$i]}"
    ck="${CKPTS[$i]}"
    low="$(echo "$ch" | tr '[:upper:]' '[:lower:]')"
    sp="training_project/configs/${low}_a10_210_splits.json"
    jname="v23-${low}"

    jid="$(sbatch --parsable \
        -A "$ACCOUNT" \
        -p "$PARTITION" \
        --gres=gpu:1 \
        --exclude=gpuh01 \
        --job-name="$jname" \
        --export="ALL,CHAR_NAME=${ch},SPLITS_JSON=${sp},CKPT_PATH=${ck}" \
        "$SBATCH_FILE")"
    echo "  [SUBMITTED] $ch -> Slurm JobID=$jid (job-name=$jname, log=logs/${jname}-${jid}.out)"
    SUBMITTED_JOBS+=("${ch}:${jid}")
done

echo "=== [Live Slurm Queue Snapshot] ==="
squeue -u "$USER" -o "%.10i %.14P %.18j %.8T %.10M %.6D %R"
printf '%s\n' "${SUBMITTED_JOBS[@]}" > runs/active_5chars_h100_jobs.txt
echo "=== Saved active job IDs to runs/active_5chars_h100_jobs.txt ==="
