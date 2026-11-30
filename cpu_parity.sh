#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${G2_RUN_ROOT:?set G2_RUN_ROOT to the results directory of this run}"
mkdir -p results "$G2_RUN_ROOT/progress"
while ! test -s "$G2_RUN_ROOT/cpu/finished.json" || ! test -s "$G2_RUN_ROOT/gpu/finished.json"; do sleep 20; done
exec 9>>"${G2_SHARED_LOCKS:-results}/device.lock"
flock 9
trap 'rc=$?; echo "$rc" > "$G2_RUN_ROOT/progress/cpu_parity.status"' EXIT
source_dir=${G2_CPU_BASE:-$HOME/.local/share/scaleforge/cpu-runtime}
export G2_BASE="$source_dir" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=1024 DNNL_PRIMITIVE_CACHE_CAPACITY=1024 G2_PRIMITIVE_CACHE_CAPACITY=1024 MALLOC_ARENA_MAX=2 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"${G2_CPU_PYTHON:-$source_dir/venv/bin/python}" -u src/cpu_parity.py --results "$G2_RUN_ROOT" >>"$G2_RUN_ROOT/progress/cpu_parity.log" 2>&1
