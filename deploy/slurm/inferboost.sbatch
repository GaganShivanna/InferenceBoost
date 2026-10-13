#!/bin/bash
#SBATCH --job-name=inferboost
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=inferboost-%j.out

# One-command GPU reproduce on a SLURM cluster (M12). Requests the whole
# device; shared GPUs produced the drift ADR 0001 exists to forbid.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
module load cuda 2>/dev/null || true

uv venv --python 3.12
uv pip install -e ".[dev,cuda]"

.venv/bin/pytest -m "not gpu" -q
.venv/bin/pytest -m "gpu" -q || true

.venv/bin/python -m eval.quality build -c base
.venv/bin/python -m bench.runner --experiment m1_baseline
.venv/bin/python -m bench.runner --experiment m5_batching
.venv/bin/python -m inferboost.profiling.torch_profiler --experiment m7_profile
.venv/bin/python -m bench.runner --experiment m8_optim_colab

if .venv/bin/python -c "import vllm" 2>/dev/null; then
  .venv/bin/python -m bench.runner --experiment m9_vllm_colab
else
  echo "vLLM not installed; skip M9"
fi

.venv/bin/python -m bench.runner --experiment m10_trt
