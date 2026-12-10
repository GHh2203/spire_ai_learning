#!/usr/bin/env bash
# Isolated non-leader RTX 5090 acting-side inference benchmark wrapper (Arms 0, 1 MPS, 2 Owner, 3 Ceiling).
#
# Safety guarantees:
#   - Binds strictly to ONE non-leader GPU via CUDA_VISIBLE_DEVICES=$GPU (never touches other GPUs!).
#   - Runs an isolated MPS daemon in /tmp/mps-bench-gpu<GPU>-<PID> and ALWAYS shuts it down on exit.
#
# Usage:
#   bash scripts/run_bench_actor_mps.sh <GPU_INDEX> [extra args passed to bench_actor_inference.py]
#
# Example (on a non-leader box, GPU 3 idle):
#   PYTHONPATH=/path/to/py PYTHON=/path/to/python bash scripts/run_bench_actor_mps.sh 3 --duration 15 --compile
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <NON_LEADER_GPU_INDEX> [extra bench_actor_inference.py args...]" >&2
  exit 2
fi

GPU="$1"
shift
if ! [[ "$GPU" =~ ^[0-9]+$ ]]; then
  echo "Error: GPU index must be a non-negative integer, got '$GPU'" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${PY_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

OUT_DIR="${OUT_DIR:-/tmp/actor-bench-gpu${GPU}-$$}"
MPS_ROOT="/tmp/mps-bench-gpu${GPU}-$$"
MPS_PIPE="${MPS_ROOT}/pipe"
MPS_LOG="${MPS_ROOT}/log"
MPS_STARTED=0

cleanup() {
  if [[ "$MPS_STARTED" -eq 1 ]]; then
    echo "[mps] Shutting down isolated MPS daemon in ${MPS_PIPE}..." >&2
    echo quit | CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE}" nvidia-cuda-mps-control >/dev/null 2>&1 || true
    sleep 1
  fi
  rm -rf "${MPS_ROOT}"
}
trap cleanup EXIT INT TERM

mkdir -p "${OUT_DIR}"

echo "=== Isolated Actor Inference Benchmark on GPU ${GPU} ==="
nvidia-smi -i "${GPU}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

# Expose ONLY the selected non-leader GPU to every child process and MPS daemon
export CUDA_VISIBLE_DEVICES="${GPU}"

echo ""
echo "[1/3] Running Arm 0 (baseline 8-proc), Arm 2 (owner B=128/256/512), Arm 3 (ceiling) WITHOUT MPS..."
"${PYTHON}" -B "${SCRIPT_DIR}/bench_actor_inference.py" \
  --preset 19m --device cuda:0 --workers 8 --worker-batch 57 \
  --server-batches 128 256 512 --arms baseline owner ceiling \
  --json-out "${OUT_DIR}/no_mps.json" "$@"

echo ""
echo "[2/3] Starting isolated CUDA MPS daemon for GPU ${GPU} in ${MPS_ROOT}..."
mkdir -p "${MPS_PIPE}" "${MPS_LOG}"
export CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE}"
export CUDA_MPS_LOG_DIRECTORY="${MPS_LOG}"
nvidia-cuda-mps-control -d
MPS_STARTED=1
sleep 1

echo "[2/3] Running Arm 1 (8-proc under CUDA MPS)..."
"${PYTHON}" -B "${SCRIPT_DIR}/bench_actor_inference.py" \
  --preset 19m --device cuda:0 --workers 8 --worker-batch 57 \
  --arms mps --json-out "${OUT_DIR}/mps.json" "$@"

echo ""
echo "[3/3] Combined Comparison Table (${OUT_DIR}):"
"${PYTHON}" -B - "${OUT_DIR}/no_mps.json" "${OUT_DIR}/mps.json" <<'PY'
import json, sys

no_mps = json.loads(open(sys.argv[1], encoding="utf-8").read())
mps = json.loads(open(sys.argv[2], encoding="utf-8").read())
r0 = no_mps["results"]["baseline"]
base = r0["decisions_per_s"]

rows = [
    ("Arm 0: baseline (8-proc)", r0),
    ("Arm 1: CUDA MPS (8-proc)", mps["results"]["mps"]),
]
for k, v in no_mps["results"].items():
    if k.startswith("owner-"):
        rows.append((f"Arm 2: {k}", v))
for bkey, sv in no_mps["results"].get("ceiling", {}).get("sweep", {}).items():
    rows.append((f"Arm 3: ceiling-{bkey}", {**sv, "total_cuda_mem_mb": no_mps["results"]["ceiling"]["cuda_mem_mb"]}))

print(f"\n{'Arm':<28} {'Dec/s':>10} {'Mtok/s':>8} {'vs Base':>8} {'p50 ms':>8} {'p99 ms':>8} {'VRAM MB':>9}")
print("-" * 86)
for label, r in rows:
    dps = r["decisions_per_s"]
    print(f"{label:<28} {dps:>10.1f} {r['m_tokens_per_s']:>8.3f} {dps/base:>7.2f}x "
          f"{r.get('batch_lat_ms_p50', 0.0):>8.3f} {r.get('batch_lat_ms_p99', 0.0):>8.3f} "
          f"{r.get('total_cuda_mem_mb', 0.0):>9.1f}")
PY
