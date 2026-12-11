#!/usr/bin/env bash
# 在大湾区大学集群登录节点 (login01 / login02) 一键初始化本项目 Conda CUDA 环境、Linux .NET 9 与 C 分词扩展
source /etc/profile
set -euo pipefail

CLUSTER_WHICH="${1:-cluster2}"
export PATH="/opt/gridview/slurm/bin:$PATH"

mkdir -p logs runs training_project/checkpoints spire_host_linux

if [ "$CLUSTER_WHICH" = "cluster2" ]; then
    echo "=== [Cluster 2 / H100] Loading apps/anaconda/anaconda-x86-0.5.2 ==="
    module load apps/anaconda/anaconda-x86-0.5.2
else
    echo "=== [Cluster 1 / 4090] Loading apps/anaconda/anaconda-1.12.3 ==="
    module load apps/anaconda/anaconda-1.12.3
fi

if [ ! -x "$PWD/.env-cuda/bin/python" ]; then
    echo "=== Creating $PWD/.env-cuda (Python 3.11) ==="
    conda create -y -p "$PWD/.env-cuda" python=3.11 pip
fi

echo "=== Installing PyTorch (CUDA) & scientific dependencies into .env-cuda ==="
"$PWD/.env-cuda/bin/pip" install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
"$PWD/.env-cuda/bin/pip" install -i https://pypi.tuna.tsinghua.edu.cn/simple torch numpy matplotlib

# 编译 C 原生高速批量分词器 _native.so
echo "=== Compiling native C tokenizer (_native.so) ==="
SERVER_SPIRE="$PWD/learning/github_projects/spire-advisor/server/spire"
if [ -f "$SERVER_SPIRE/_native.c" ]; then
    gcc -O3 -shared -fPIC "$SERVER_SPIRE/_native.c" -o "$SERVER_SPIRE/_native.so"
    echo "[OK] Built $SERVER_SPIRE/_native.so"
fi

# 检查用户态 Linux x64 .NET 9 Runtime ($HOME/.dotnet9)
if [ ! -x "$HOME/.dotnet9/dotnet" ]; then
    echo "=== Installing user-space .NET 9.0 Linux x64 runtime into $HOME/.dotnet9 ==="
    mkdir -p "$HOME/.dotnet9"
    if command -v curl >/dev/null 2>&1; then
        curl -sSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh
        bash /tmp/dotnet-install.sh --channel 9.0 --runtime dotnet --install-dir "$HOME/.dotnet9"
    else
        echo "[WARN] 登录节点无法直连外网下载 .NET 9，可通过 sync_to_gbu_h100.sh 直接从 spire5070 同步预置 .dotnet9 目录！"
    fi
fi

echo "=== Checking Slurm Partitions ==="
sinfo -o '%P %a %l %D %t %G %N' || true
echo "=== Bootstrap Complete! Ready to run sbatch gpu_smoke.sbatch cuda ==="
