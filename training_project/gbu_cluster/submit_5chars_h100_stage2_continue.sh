#!/usr/bin/env bash
# 在 Stage-1 (8.0h ~2200局 + 第 1 次 80 局盲测) 结束后, 通过 Slurm --dependency=afterany 无缝自动接力续训:
#   - Stage-2: 续训至累计 24.0h (~7,000 局/角色) + 自动跑第 2 次 80 局盲测与权重归档;
#   - Stage-3: 续训至满额 15,000 局/角色 (累计 ~54.0h 上限) + 自动跑终局第 3 次 80 局盲测与最终权重导出!
source /etc/profile
set -euo pipefail
export PATH="/opt/gridview/slurm/bin:$PATH"

ACCOUNT="${SLURM_ACCOUNT:-sci_hkzhang}"
PARTITION="${SLURM_PARTITION:-NV_H100}"
SBATCH_FILE="training_project/gbu_cluster/spire_v23_h100_marathon.sbatch"

declare -a CHARS=("DEFECT" "IRONCLAD" "SILENT" "REGENT" "NECROBINDER")
declare -a STAGE1_JIDS=("346487" "346488" "346489" "346490" "346500")
declare -a CKPTS=(
    "training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt"
    "training_project/checkpoints/IRONCLAD-s49r4-h18-v97070-ema.pt"
    "training_project/checkpoints/SILENT-s59r4-h18-v244774-ema.pt"
    "training_project/checkpoints/REGENT-s58r4-h15-v64618-ema.pt"
    "training_project/checkpoints/NECROBINDER-s50r4-h12-v107696-ema.pt"
)

echo "=== [Chaining Stage-2 (~7,000 eps + Blind80) & Stage-3 (Full 15,000 eps + Blind80) on $PARTITION] ==="
STAGE2_LINES=()
STAGE3_LINES=()
for i in "${!CHARS[@]}"; do
    ch="${CHARS[$i]}"
    s1_jid="${STAGE1_JIDS[$i]}"
    ck="${CKPTS[$i]}"
    low="$(echo "$ch" | tr '[:upper:]' '[:lower:]')"
    sp="training_project/configs/${low}_a10_210_splits.json"

    # Stage 2: 接力 Stage 1, 累计训练至 24.0h (~7,000 局) 后自动执行中期 80 局盲测揭盲
    s2_jid="$(sbatch --parsable \
        -A "$ACCOUNT" \
        -p "$PARTITION" \
        --gres=gpu:1 \
        --exclude=gpuh01 \
        --time=19:00:00 \
        --dependency="afterany:${s1_jid}" \
        --job-name="v23s2-${low}" \
        --export="ALL,CHAR_NAME=${ch},SPLITS_JSON=${sp},CKPT_PATH=${ck},TARGET_EPS=15000,MAX_TRAIN_HOURS=24.00,ENVS_CNT=18" \
        "$SBATCH_FILE")"

    # Stage 3: 接力 Stage 2, 一鼓作气冲满 15,000 局 (给足累计 60.0h 训练预算) 后执行终局 80 局盲测揭盲
    s3_jid="$(sbatch --parsable \
        -A "$ACCOUNT" \
        -p "$PARTITION" \
        --gres=gpu:1 \
        --exclude=gpuh01 \
        --time=40:00:00 \
        --dependency="afterany:${s2_jid}" \
        --job-name="v23s3-${low}" \
        --export="ALL,CHAR_NAME=${ch},SPLITS_JSON=${sp},CKPT_PATH=${ck},TARGET_EPS=15000,MAX_TRAIN_HOURS=60.00,ENVS_CNT=18" \
        "$SBATCH_FILE")"

    echo "  [CHAINED] $ch: Stage1($s1_jid, ~2200ep+Blind80) -> Stage2($s2_jid, ~7000ep+Blind80) -> Stage3($s3_jid, 15000ep+Blind80)"
    STAGE2_LINES+=("${ch}:stage2:${s2_jid}")
    STAGE3_LINES+=("${ch}:stage3:${s3_jid}")
done

printf '%s\n' "${STAGE2_LINES[@]}" "${STAGE3_LINES[@]}" > runs/chained_stage2_stage3_h100_jobs.txt
squeue -u "$USER" -o "%.10i %.10P %.18j %.8T %.10M %.11l %R" | grep -E "JOBID|v23"
