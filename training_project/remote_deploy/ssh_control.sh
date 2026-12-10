#!/usr/bin/env bash
# Mac 端通过 Tailscale SSH 远程操控 Windows RTX 5070 Ti (16GB) 笔记本一键脚本
set -euo pipefail

REMOTE_HOST="${SPIRE_REMOTE_HOST:-100.87.184.48}"
REMOTE_USER="${SPIRE_REMOTE_USER:-高寒}"
REMOTE_DIR="${SPIRE_REMOTE_DIR:-D:/spire_ai_learning}"
WSL_REPO_DIR="${SPIRE_WSL_DIR:-/mnt/d/spire_ai_learning}"
REPO_URL="https://github.com/GHh2203/spire_ai_learning.git"
BRANCH="learn"

SSH_CFG_TMP="$(mktemp -t spire5070_ssh_cfg.XXXXXX)"
trap 'rm -f "$SSH_CFG_TMP"' EXIT
cat > "$SSH_CFG_TMP" <<EOF
Host spire5070
    HostName ${REMOTE_HOST}
    User ${REMOTE_USER}
    IdentityFile ~/.ssh/id_ed25519
    BatchMode yes
    StrictHostKeyChecking accept-new
    ConnectTimeout 8
EOF
SSH_CMD=(ssh -F "$SSH_CFG_TMP" spire5070)

check_port22() {
  if ! nc -vz -G 4 "$REMOTE_HOST" 22 >/dev/null 2>&1; then
    echo "❌ 无法连接 ${REMOTE_HOST}:22 (Tailscale 在线，但 Windows 防火墙公用网络规则或 sshd 未放行 22 端口)。"
    echo "请在 Windows 笔记本【管理员 PowerShell】中运行以下两行放行 Tailscale 网卡的 22 端口："
    echo ""
    echo "  Start-Service sshd"
    echo "  Set-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -Profile Any -Enabled True"
    echo ""
    exit 1
  fi
}

cmd="${1:-help}"
case "$cmd" in
  check)
    check_port22
    "${SSH_CMD[@]}" "whoami && nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv && wsl -d Ubuntu -- bash -lc \"~/spire_venv/bin/python -c 'import torch; print(\\\"WSL2_CUDA=\\\", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.__version__)'\""
    ;;

  sync-bundle)
    check_port22
    REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
    BUNDLE_TMP="$(mktemp -t spire_sync.XXXXXX.bundle)"
    git -C "$REPO_ROOT" bundle create "$BUNDLE_TMP" "$BRANCH"
    scp -F "$SSH_CFG_TMP" "$BUNDLE_TMP" "spire5070:${REMOTE_DIR}/sync.bundle"
    rm -f "$BUNDLE_TMP"
    "${SSH_CMD[@]}" "powershell -NoProfile -Command \"git -C '$REMOTE_DIR' fetch '$REMOTE_DIR/sync.bundle' ${BRANCH}:refs/remotes/bundle/${BRANCH}; git -C '$REMOTE_DIR' reset --hard refs/remotes/bundle/${BRANCH}; Remove-Item -Force '$REMOTE_DIR/sync.bundle'; git -C '$REMOTE_DIR' log -1 --oneline\""
    ;;

  deploy)
    check_port22
    "${SSH_CMD[@]}" "powershell -NoProfile -Command \"if (Test-Path '$REMOTE_DIR/.git') { git -C '$REMOTE_DIR' fetch origin; git -C '$REMOTE_DIR' checkout $BRANCH; git -C '$REMOTE_DIR' pull origin $BRANCH } else { git clone -b $BRANCH $REPO_URL '$REMOTE_DIR' }; powershell -ExecutionPolicy Bypass -File '$REMOTE_DIR/training_project/remote_deploy/bootstrap_5070ti.ps1'\" && wsl -d Ubuntu -- bash -lc \"bash '$WSL_REPO_DIR/training_project/remote_deploy/bootstrap_wsl2_5070ti.sh'\""
    ;;

  verify-gpu)
    check_port22
    UPDATES="${2:-40}"
    "${SSH_CMD[@]}" "wsl -d Ubuntu -- bash -lc \"cd '$WSL_REPO_DIR' && ~/spire_venv/bin/python training_project/v2_trainer/gpu_real_checkpoint_benchmark.py --device cuda --updates $UPDATES\""
    ;;

  train-route-b)
    check_port22
    SEEDS="${2:-200}"
    "${SSH_CMD[@]}" "wsl -d Ubuntu -- bash -lc \"cd '$WSL_REPO_DIR' && ~/spire_venv/bin/python training_project/v2_trainer/train_route_b_5070ti_gpu.py --device cuda --eval-seeds $SEEDS\""
    ;;

  eval-baseline)
    check_port22
    SEEDS="${2:-50}"
    "${SSH_CMD[@]}" "wsl -d Ubuntu -- bash -lc \"cd '$WSL_REPO_DIR' && ~/spire_venv/bin/python training_project/v2_trainer/ab_panel_eval.py --base-checkpoint training_project/checkpoints/DEFECT-S48-v31332-ema.pt --panel training_project/spirenet/eval/panels/DEFECT-a10-blind1000.json --host-config training_project/spirenet/py/configs/hosts/windows_lowmem.toml --limit-seeds $SEEDS --device cuda\""
    ;;

  train-v2)
    check_port22
    "${SSH_CMD[@]}" "wsl -d Ubuntu -- bash -lc \"mkdir -p '$WSL_REPO_DIR/training_project/runs' && cd '$WSL_REPO_DIR' && nohup ~/spire_venv/bin/python training_project/v2_trainer/finetune_enhanced_v2.py --config training_project/configs/laptop_5070ti_defect_v2_ft.json > '$WSL_REPO_DIR/training_project/runs/v2_train.out.log' 2> '$WSL_REPO_DIR/training_project/runs/v2_train.err.log' < /dev/null & echo '已在 WSL2 RTX 5070 Ti 后台启动 V2 冻结主干微调训练！'\""
    ;;

  train-official-ppo)
    check_port22
    "${SSH_CMD[@]}" "wsl -d Ubuntu -- bash -lc \"mkdir -p '$WSL_REPO_DIR/training_project/runs' && cd '$WSL_REPO_DIR/training_project/spirenet/py' && nohup ~/spire_venv/bin/python -B -m spire.train --config ../../configs/laptop_5070ti_defect_4m_ppo.json > '$WSL_REPO_DIR/training_project/runs/official_ppo.out.log' 2> '$WSL_REPO_DIR/training_project/runs/official_ppo.err.log' < /dev/null & echo '已在 WSL2 RTX 5070 Ti 后台启动官方 SpireNet 单进程多线程低内存 PPO 训练！'\""
    ;;

  logs)
    check_port22
    "${SSH_CMD[@]}" "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv && wsl -d Ubuntu -- bash -lc \"ls -lh '$WSL_REPO_DIR/training_project/results_5070ti' 2>/dev/null || true; tail -n 20 '$WSL_REPO_DIR/training_project/runs/defect_v2_adapter_ft/metrics.jsonl' 2>/dev/null || true\""
    ;;

  *)
    echo "用法: bash training_project/remote_deploy/ssh_control.sh {check|sync-bundle|deploy|verify-gpu [UPDATES]|train-route-b [SEEDS]|eval-baseline [SEEDS]|train-v2|train-official-ppo|logs}"
    ;;
esac
