#!/usr/bin/env bash
# Mac 端通过 Tailscale SSH 远程操控 Windows RTX 5070 Ti (16GB) 笔记本一键脚本
set -euo pipefail

REMOTE_HOST="${SPIRE_REMOTE_HOST:-100.87.184.48}"
REMOTE_USER="${SPIRE_REMOTE_USER:-高寒}"
REMOTE_DIR="${SPIRE_REMOTE_DIR:-C:/spire_ai_learning}"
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
    "${SSH_CMD[@]}" "whoami && nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv"
    ;;

  deploy)
    check_port22
    "${SSH_CMD[@]}" "powershell -NoProfile -Command \"if (Test-Path '$REMOTE_DIR/.git') { git -C '$REMOTE_DIR' fetch origin; git -C '$REMOTE_DIR' checkout $BRANCH; git -C '$REMOTE_DIR' pull origin $BRANCH } else { git clone -b $BRANCH $REPO_URL '$REMOTE_DIR' }; powershell -ExecutionPolicy Bypass -File '$REMOTE_DIR/training_project/remote_deploy/bootstrap_5070ti.ps1'\""
    ;;

  eval-baseline)
    check_port22
    SEEDS="${2:-50}"
    "${SSH_CMD[@]}" "powershell -NoProfile -Command \"cd '$REMOTE_DIR'; .\.venv\Scripts\python.exe training_project/v2_trainer/ab_panel_eval.py --base-checkpoint training_project/checkpoints/DEFECT-S48-v31332-ema.pt --panel training_project/spirenet/eval/panels/DEFECT-a10-blind1000.json --host-config training_project/spirenet/py/configs/hosts/windows_lowmem.toml --limit-seeds $SEEDS --device cuda\""
    ;;

  train-v2)
    check_port22
    "${SSH_CMD[@]}" "powershell -NoProfile -Command \"cd '$REMOTE_DIR'; Start-Process -NoNewWindow -RedirectStandardOutput '$REMOTE_DIR/training_project/runs/v2_train.out.log' -RedirectStandardError '$REMOTE_DIR/training_project/runs/v2_train.err.log' -FilePath '$REMOTE_DIR/.venv/Scripts/python.exe' -ArgumentList 'training_project/v2_trainer/finetune_enhanced_v2.py --config training_project/configs/laptop_5070ti_defect_v2_ft.json'; Write-Host '已在后台启动 5070 Ti V2 冻结主干微调训练！'\""
    ;;

  train-official-ppo)
    check_port22
    "${SSH_CMD[@]}" "powershell -NoProfile -Command \"cd '$REMOTE_DIR/training_project/spirenet/py'; Start-Process -NoNewWindow -RedirectStandardOutput '$REMOTE_DIR/training_project/runs/official_ppo.out.log' -RedirectStandardError '$REMOTE_DIR/training_project/runs/official_ppo.err.log' -FilePath '$REMOTE_DIR/.venv/Scripts/python.exe' -ArgumentList '-B -m spire.train --config ../../configs/laptop_5070ti_defect_4m_ppo.json'; Write-Host '已在后台启动官方 SpireNet 单进程多线程低内存 PPO 训练！'\""
    ;;

  logs)
    check_port22
    "${SSH_CMD[@]}" "powershell -NoProfile -Command \"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv; if (Test-Path '$REMOTE_DIR/training_project/runs/defect_v2_adapter_ft/metrics.jsonl') { Get-Content -Tail 20 '$REMOTE_DIR/training_project/runs/defect_v2_adapter_ft/metrics.jsonl' }\""
    ;;

  *)
    echo "用法: bash training_project/remote_deploy/ssh_control.sh {check|deploy|eval-baseline [N]|train-v2|train-official-ppo|logs}"
    ;;
esac
