#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
git -C "$repo" merge-base --is-ancestor a662495306e181a2e9cbfaaa1245d8a8135c7a5a "$rev"
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/dpti-check.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/dpti_preflight_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
python -B -u "$code/scripts/publish_dpti_preflight.py" "$repo" "$rev" 2>&1 | tee "$code/launcher.log"
