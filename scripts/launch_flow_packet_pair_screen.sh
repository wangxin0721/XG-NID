#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "${1:?main repository required}" && git rev-parse --show-toplevel)
rev=${2:?source commit required}
[[ $rev =~ ^[0-9a-f]{40}$ ]]
base="$repo/tmp/flow_packet_pair_screen_v1"
mkdir -p "$base"
code="$base/code-$rev"
if [[ ! -e "$code" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" -c filter.lfs.process= -c filter.lfs.smudge= \
    -c filter.lfs.required=false worktree add --detach "$code" "$rev"
fi
[[ $(git -C "$code" rev-parse HEAD) == "$rev" ]]
git -C "$code" diff --quiet "$rev" -- src scripts configs docs/flow_packet_pair_screen_v1.md
[[ -z $(git -C "$code" ls-files --others --exclude-standard -- src scripts configs) ]]
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -u "$code/scripts/launch_flow_packet_pair_screen.py" "$repo" "$rev" \
  "$repo/data/processed/CICIoT2023_processed/processed" 2>&1 | tee -a "$base/launch.log"
