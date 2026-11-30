#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${G2_DIAGNOSTIC_OUT:?set G2_DIAGNOSTIC_OUT to an explicit diagnostic directory}"
mkdir -p results
export G2_BASE=${G2_GPU_BASE:-$HOME/.local/share/scaleforge/runtime}
export PYTHONPATH=${G2_GPU_PKG:-$G2_BASE/pkg}
export CUDA_VISIBLE_DEVICES=${G2_GPU_ID:-0} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=${G2_GPU_PYTHON:-$HOME/.local/share/scaleforge/gpu-venv/bin/python}
exec 8>>"${G2_SHARED_LOCKS:-results}/diagnostic.lock"
flock 8
exec 9>>"${G2_SHARED_LOCKS:-results}/device.lock"
flock 9
taskset -c "${G2_DIAG_CPUS:-8-11}" "$py" -u src/diagnose.py --output "$G2_DIAGNOSTIC_OUT" "$@"
