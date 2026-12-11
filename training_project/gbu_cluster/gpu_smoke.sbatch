#!/usr/bin/env bash
#SBATCH --job-name=gpu-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
source /etc/profile
export EXPECTED_BACKEND="${1:?pass cuda or hip}"
case "$EXPECTED_BACKEND" in
    cuda) nvidia-smi -L ;;
    hip) module load compiler/dtk/dtk-26.04 ;;
    *) printf 'Expected cuda or hip\n' >&2; exit 2 ;;
esac
python_bin="$PWD/.env-${EXPECTED_BACKEND}/bin/python"
"$python_bin" - <<'PY'
import os
import torch

backend = os.environ['EXPECTED_BACKEND']
print('PyTorch:', torch.__version__)
print('CUDA runtime:', torch.version.cuda, 'HIP runtime:', torch.version.hip)
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
actual = 'hip' if torch.version.hip else 'cuda' if torch.version.cuda else 'cpu'
assert actual == backend, (actual, backend)
print('GPU:', torch.cuda.get_device_name(0))
x = torch.tensor([1.0, 2.0, 3.0], device='cuda', requires_grad=True)
x.square().sum().backward()
torch.cuda.synchronize()
assert x.grad is not None and torch.equal(x.grad.cpu(), torch.tensor([2., 4., 6.]))
print('GPU forward and backward OK')
PY
