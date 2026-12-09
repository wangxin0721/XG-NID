#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "${1:?main repository required}" && git rev-parse --show-toplevel)
rev=${2:?exact source commit required}
shift 2
[[ $rev =~ ^[[:xdigit:]]{40}$ ]]
if [[ ${CONDA_DEFAULT_ENV:-} != wx ]]; then
  . "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate wx
fi
set -u
mkdir -p "$repo/tmp/h2-window-joint-v2"
code=$(mktemp -d "$repo/tmp/h2-window-joint-v2/github-source.XXXXXXXX")
git -C "$repo" archive "$rev" configs src scripts experiments/h2_window_joint_v2 | tar -x -C "$code"
cd "$repo"
export PYTHONPATH="$code/src:$code/scripts"
entry=github_preflight.py
if [[ ${1:-} == --screen ]]; then
  entry=screen.py
  shift
fi
exec python -u -B "$code/experiments/h2_window_joint_v2/$entry" "$repo" "$rev" "$@"
