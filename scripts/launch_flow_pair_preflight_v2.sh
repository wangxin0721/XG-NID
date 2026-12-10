#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$1" && pwd)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/flow-pair-v2-code.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/flow_pair_preflight_v2.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
out="$repo/outputs/flow_pair_preflight_v2"
python -B "$code/scripts/flow_pair_preflight_v2.py" --repo "$repo" --out "$out"
python -B -c 'import sys; from pathlib import Path; from publish_flow_pair_preflight import main; from flow_pair_preflight_v2 import OUT; main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], OUT, "flow_pair_preflight_v2.py")' "$repo" "$code" "$rev"
