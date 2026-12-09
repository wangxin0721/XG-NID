#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "${1:?main repository required}" && git rev-parse --show-toplevel)
rev=${2:?source commit required}
stage=${3:-preflight}
[[ $rev =~ ^[0-9a-f]{40}$ ]]
case "$stage" in preflight|screen) ;; *) exit 2 ;; esac
if [[ ${CONDA_DEFAULT_ENV:-} != wx ]]; then
  . "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate wx
fi
set -u
base="$repo/tmp/flow-hard-packet-v1"
mkdir -p "$base"
code="$base/code-$rev"
if [[ ! -e "$code" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C "$repo" -c filter.lfs.process= -c filter.lfs.smudge= \
    -c filter.lfs.required=false worktree add --detach "$code" "$rev"
fi
[[ $(git -C "$code" rev-parse HEAD) == "$rev" ]]
git -C "$code" diff --quiet "$rev" -- src scripts configs experiments/flow_hard_packet_v1
[[ -z $(git -C "$code" ls-files --others --exclude-standard -- src scripts configs experiments/flow_hard_packet_v1) ]]
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -u "$code/experiments/flow_hard_packet_v1/launch.py" "$repo" "$rev" "$stage" \
  2>&1 | tee -a "$base/$stage.log"
