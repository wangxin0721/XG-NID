#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$1" && pwd)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/flow-pair-code.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
out="$repo/outputs/flow_pair_preflight_v1"
python -B "$code/scripts/flow_pair_preflight.py" --repo "$repo" --out "$out"
python -B "$code/scripts/publish_flow_pair_preflight.py" "$repo" "$code" "$rev"
