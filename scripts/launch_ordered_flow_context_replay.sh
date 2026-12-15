#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 322bdb8a52e4f659dabaa894d2572077d2cdbf17 ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/ordered-flow-context.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/ordered_flow_context_replay_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B -u "$code/scripts/launch_ordered_flow_context.py" "$repo" "$rev" 2>&1 |
    (trap '' INT TERM HUP; tee -a "$repo/tmp/ordered_flow_context_replay_v1.log")
