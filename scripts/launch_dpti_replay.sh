#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
git -C "$repo" merge-base --is-ancestor 18045cc2f6400e5881f1265dd23e1bf24db1a3a9 "$rev"
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/dpti-v1.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/dpti_replay_v1.md docs/dpti_midpoint_addendum.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
python -B -u "$code/scripts/publish_dpti_replay.py" "$repo" "$rev" 2>&1 | tee "$code/launcher.log"
