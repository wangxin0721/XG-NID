#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 7aeea720f82bd01f8eb3846fec8d40a74e29ecdc ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/dpti-screen.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/dpti_preflight_v1.md docs/dpti_screen_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B -u "$code/scripts/launch_dpti_screen.py" "$repo" "$rev" 2>&1 |
    (trap '' INT TERM HUP; tee -a "$repo/tmp/dpti_screen_v1.log")
