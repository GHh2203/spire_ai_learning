#!/usr/bin/env bash
# 一键将本工程代码、官方 27.86M 权重、以及 spire5070 上已编译好的 Linux .NET 9 + SpireHost 运行包同步至学校集群
set -euo pipefail

TARGET_HOST="${1:-gbu-h100}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_PROJ="projects/spire_ai_learning"

echo "=== [1/3] 在 $TARGET_HOST 创建目标工程目录 ~/$REMOTE_PROJ ==="
ssh "$TARGET_HOST" "mkdir -p \"\$HOME/$REMOTE_PROJ/training_project/checkpoints\" \"\$HOME/$REMOTE_PROJ/logs\" \"\$HOME/$REMOTE_PROJ/runs\" \"\$HOME/.dotnet9\""

echo "=== [2/3] 使用 rsync 增量同步本地工程源码到 $TARGET_HOST:~/$REMOTE_PROJ/ ==="
rsync -avz --exclude '.git' --exclude '__pycache__' --exclude '*.pyc' \
    --exclude '.env-cuda' --exclude '.env-hip' --exclude 'runs' \
    "$REPO_ROOT/" "$TARGET_HOST:$REMOTE_PROJ/"

echo "=== [3/3] 从校园网内节点 spire5070 局域网高速直传 27.86M 权重、Linux .NET 9 与 SpireHost 游戏引擎包 ==="
echo "    (走校园网内网 10.10.x.x 千兆/万兆直传，无需绕行校外公网！)"
ssh spire5070 "wsl -d Ubuntu -u gaohan -- bash -lc '
    if [ -f ~/.ssh/gbu_cluster2.key ] || [ -f /mnt/c/Users/高寒/.ssh/gbu_cluster2.key ]; then
        KEY_P=\$( [ -f ~/.ssh/gbu_cluster2.key ] && echo ~/.ssh/gbu_cluster2.key || echo /tmp/gbu_k )
        if [ ! -f ~/.ssh/gbu_cluster2.key ]; then cp /mnt/c/Users/高寒/.ssh/gbu_cluster2.key /tmp/gbu_k && chmod 600 /tmp/gbu_k; fi
        rsync -avz -e \"ssh -p 18022 -i \$KEY_P -o StrictHostKeyChecking=accept-new\" /home/gaohan/.dotnet9/ sci_hangao@10.10.4.99:.dotnet9/
        rsync -avz -e \"ssh -p 18022 -i \$KEY_P -o StrictHostKeyChecking=accept-new\" /home/gaohan/spire_host_linux/ sci_hangao@10.10.4.99:$REMOTE_PROJ/spire_host_linux/
        rsync -avz -e \"ssh -p 18022 -i \$KEY_P -o StrictHostKeyChecking=accept-new\" /mnt/d/spire_ai_learning/training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt sci_hangao@10.10.4.99:$REMOTE_PROJ/training_project/checkpoints/
        rm -f /tmp/gbu_k
    else
        echo \"[提示] 若需局域网直传大文件，也可通过本机 ProxyJump 直接传输\"
    fi
'" || true

echo "=== 同步完成！ ==="
