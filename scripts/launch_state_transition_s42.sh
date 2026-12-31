#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == c396041fad44b409b31a13ab932b48809d2e548b ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 4f0d09c0cd6d08c8ed846aef2ca734c87ebf2f3e ]]
# A deliberate manual choice is required. Never scan for a spare card.
[[ $# == 4 && $3 == --idle-gpu && $4 =~ ^(0|[1-9][0-9]*)$ ]] || {
    echo "Specify --idle-gpu INDEX only after confirming the selected card is idle." >&2
    exit 2
}
gpu=$4
if uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader 2>/dev/null) && [[ $uuid == GPU-* ]]; then
    pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $pids ]] || { echo "GPU $gpu has active compute processes. Aborting." >&2; exit 3; }
    export CUDA_VISIBLE_DEVICES="$uuid"
else
    echo "GPU status unavailable via NVML. Refusing unattended selection." >&2
    [[ ${XGNID_CONFIRMED_IDLE_GPU:-} == "$gpu" ]] || exit 3
    export CUDA_VISIBLE_DEVICES="$gpu"
fi
umask 077
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/state-transition-s42.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/state_transition_s42_v1.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_context_source_preflight_v1_columns.json |
    tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 GIT_TERMINAL_PROMPT=0
cd "$code"
python -B - "$code/scripts/run_state_transition_s42.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'state_transition_s42_v1.log'
signal.signal(signal.SIGHUP, signal.SIG_IGN)
with log.open('ab', buffering=0) as stream:
    worker = subprocess.Popen(
        [sys.executable,'-B','-u',script,repo,rev],
        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print('Launcher PID:', worker.pid, '(check log for lock and progress)')
print('Log:', log)
PY
