#!/usr/bin/env bash
# RTX 5070 Ti (12GB, sm_120) + 16GB RAM 笔记本 WSL2 Ubuntu 一键训练环境配置与宿主编译脚本
# 解决 Windows 591.74 用户态 nvcuda.dll 对 GB205 Fatbin 选择器的缺陷，同时原生解锁 Linux fork(2) ExIt 树搜索！
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

REPO_DIR="${1:-/mnt/d/spire_ai_learning}"
VENV_DIR="${HOME}/spire_venv"

echo "=== [1/4] 检查 WSL2 直通 RTX 5070 Ti GPU 状态 ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== [2/4] 创建 WSL2 ext4 高速虚拟环境 (${VENV_DIR}) 并安装 PyTorch CUDA 13.0 ==="
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/python" -m pip install --no-cache-dir numpy pytest matplotlib -i https://mirrors.nju.edu.cn/pypi/web/simple/
"${VENV_DIR}/bin/python" -m pip install --no-cache-dir "torch>=2.12" \
  --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu130/ \
  --extra-index-url https://mirrors.nju.edu.cn/pypi/web/simple/

"${VENV_DIR}/bin/python" -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0), 'CC:', torch.cuda.get_device_capability(0))"

echo "=== [2.5/4] 编译原生 C 批量 Tokenizer 加速模块 (_native.so) ==="
if command -v gcc >/dev/null 2>&1; then
  "${VENV_DIR}/bin/python" -B "${REPO_DIR}/training_project/spirenet/py/native/build.py"
fi

echo "=== [3/4] 检查 Steam《杀戮尖塔 2》目录 (如已下载则自动编译 SpireHost) ==="
STS2_WIN="/mnt/c/aba/steamapps/common/Slay the Spire 2"
if [ -f "${STS2_WIN}/SlayTheSpire2.pck" ]; then
  echo "检测到《杀戮尖塔 2》本体: ${STS2_WIN}，开始构建 SpireHost..."
  cd "${REPO_DIR}/training_project/spirenet"
  "${VENV_DIR}/bin/python" host/tools/prepare_game_dir.py "${STS2_WIN}"
  if command -v dotnet >/dev/null 2>&1; then
    bash host/make-publicized.sh
    dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
    host/out/bin/SpireHost/release/SpireHost --export-vocab host/out/vocab-export --merge host/vocab/vocab.json
    cp host/out/vocab-export/catalog.json host/vocab/
    dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
  fi
else
  echo "提示: 当前 ${STS2_WIN} 尚未下载《杀戮尖塔 2》，已就绪官方 19M/27M 权重 GPU 评测微调与 577 卡纯 Python 全局模拟器 GPU 训练！"
fi

echo "=== [4/4] WSL2 5070 Ti 训练环境全部就绪 ==="
