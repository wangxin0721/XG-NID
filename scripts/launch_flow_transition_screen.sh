#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 55c165db6e0b83d16b18a8bb1a87bdedc8251079 ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/flow-transition-screen.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/flow_transition_preflight_v1.md docs/flow_transition_screen_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B -u "$code/scripts/launch_flow_transition_screen.py" "$repo" "$rev" 2>&1 |
    (trap '' INT TERM HUP; tee -a "$repo/tmp/flow_transition_screen_v1.log")
