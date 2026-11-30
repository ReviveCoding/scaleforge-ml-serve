#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${G2_ANALYSIS_OUT:?set G2_ANALYSIS_OUT to a fresh analysis directory}"
: "${G2_REPORT_OUTPUT:?set G2_REPORT_OUTPUT to a fresh report path}"
root=${G2_INPUT_ROOT:-$PWD}
py=${G2_ANALYSIS_PYTHON:-python3}
if test -e "$G2_ANALYSIS_OUT" || test -e "$G2_REPORT_OUTPUT"; then
  echo 'Analysis and report destinations must be fresh' >&2
  exit 1
fi
"$py" analysis/audit.py "$root" --output "$G2_ANALYSIS_OUT"
"$py" analysis/independent_check.py "$root" --analysis-dir "$G2_ANALYSIS_OUT"
"$py" analysis/check_design.py "$root" --analysis-dir "$G2_ANALYSIS_OUT"
"$py" analysis/make_report.py --root "$root" --analysis-dir "$G2_ANALYSIS_OUT" --output "$G2_REPORT_OUTPUT"
