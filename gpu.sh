#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${G2_RUN_ROOT:?set G2_RUN_ROOT to an explicit future run directory}"
if test -e "$G2_RUN_ROOT/gpu"; then echo "gpu destination exists; use the Python CLI for validated resume" >&2; exit 1; fi
mkdir -p "$G2_RUN_ROOT/progress" results
export G2_BASE=${G2_GPU_BASE:-$HOME/.local/share/scaleforge/runtime}
export PYTHONPATH=${G2_GPU_PKG:-$G2_BASE/pkg}
export CUDA_VISIBLE_DEVICES=${G2_GPU_ID:-0} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=${G2_GPU_PYTHON:-$HOME/.local/share/scaleforge/gpu-venv/bin/python}
exec 8>>"${G2_SHARED_LOCKS:-results}/diagnostic.lock"
flock 8
exec 9>>"${G2_SHARED_LOCKS:-results}/device.lock"
flock 9
trap 'rc=$?; echo "$rc" >"$G2_RUN_ROOT/progress/gpu.status"' EXIT
# The Python entry point checks the site queue and device before CUDA initialization.
if test -e "$G2_RUN_ROOT/gpu"; then echo "gpu destination appeared while waiting for the lock" >&2; exit 1; fi
resume=()
while true; do
 if taskset -c "${G2_DIAG_CPUS:-8-11}" "$py" -u src/run_gpu.py cert --output "$G2_RUN_ROOT/gpu" "${resume[@]}" >>"$G2_RUN_ROOT/progress/gpu.log" 2>&1; then break; else rc=$?; fi
 if test "$rc" -ne 75; then exit "$rc"; fi
 if test -f "$G2_RUN_ROOT/gpu/model_identity.json"; then resume=(--resume); fi
 sleep 15
done
while true; do
 if taskset -c "${G2_DIAG_CPUS:-8-11}" "$py" -u src/run_gpu.py bench --output "$G2_RUN_ROOT/gpu" --resume >>"$G2_RUN_ROOT/progress/gpu.log" 2>&1; then break; else rc=$?; fi
 if test "$rc" -ne 75; then exit "$rc"; fi
 sleep 15
done
