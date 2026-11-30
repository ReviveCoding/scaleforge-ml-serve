#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${G2_RUN_ROOT:?set G2_RUN_ROOT to an explicit future run directory}"
if [[ ${1:-} == adapter-pilot ]]; then
  output="$G2_RUN_ROOT/cpu_adapter_pilot"
  script=src/cpu_adapter_pilot.py
  label=cpu_adapter_pilot
else
  output="$G2_RUN_ROOT/cpu"
  script=src/run_cpu.py
  label=cpu
fi
if test -e "$output"; then echo "CPU destination exists" >&2; exit 1; fi
mkdir -p "$G2_RUN_ROOT/progress" results
# Keep the shared identity used by the diagnostic and parity launchers.
exec 9>>"${G2_SHARED_LOCKS:-results}/device.lock"
flock 9
trap 'rc=$?; echo "$rc" > "$G2_RUN_ROOT/progress/$label.status"' EXIT
cpu_source=${G2_CPU_BASE:-$HOME/.local/share/scaleforge/cpu-runtime}
export G2_BASE="$cpu_source" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=1024 DNNL_PRIMITIVE_CACHE_CAPACITY=1024 G2_PRIMITIVE_CACHE_CAPACITY=1024 MALLOC_ARENA_MAX=2 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"${G2_CPU_PYTHON:-$cpu_source/venv/bin/python}" -u "$script" --output "$output" >"$G2_RUN_ROOT/progress/$label.log" 2>&1
