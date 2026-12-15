#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == e71bfd6de0723dcd20e4875da223e2a1d41042d6 ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/conditional-pair.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/conditional_pair_preflight_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B -u "$code/scripts/launch_conditional_pair_preflight.py" "$repo" "$rev" 2>&1 |
    (trap '' INT TERM HUP; tee -a "$repo/tmp/conditional_pair_preflight_v1.log")
