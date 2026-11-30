#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${G2_RUN_ROOT:?set G2_RUN_ROOT to the results directory for this run}"
py=${G2_GPU_PYTHON:-$HOME/.local/share/scaleforge/gpu-venv/bin/python}
export CUDA_VISIBLE_DEVICES=${G2_GPU_ID:-0} HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export G2_BASE=${G2_GPU_BASE:-$HOME/.local/share/scaleforge/runtime}
export PYTHONPATH=${G2_GPU_PKG:-$G2_BASE/pkg}
mkdir -p "${G2_SHARED_LOCKS:-results}"
exec 8>>"${G2_SHARED_LOCKS:-results}/diagnostic.lock"
flock 8
exec 9>>"${G2_SHARED_LOCKS:-results}/device.lock"
flock 9
exec "$py" -B src/adapter_pilot.py --output "$G2_RUN_ROOT/adapter_pilot"
