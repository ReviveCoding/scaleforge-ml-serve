#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${G2_RUN_ROOT:?set G2_RUN_ROOT to the future run directory}"
: "${G2_HOST_OUTPUT:?set G2_HOST_OUTPUT to a fresh CSV path}"
: "${G2_GPU_ID:?select a GPU UUID or index}"
exec python3 src/telemetry_e7.py --output "$G2_HOST_OUTPUT" --status-root "$G2_RUN_ROOT/progress" --gpu "$G2_GPU_ID"
