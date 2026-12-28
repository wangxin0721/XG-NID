#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 22cec82a5da7a36176ad07693b26b120a303a747 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == a2e14bb495a8f73318309604ac3966989422908a ]]
umask 077
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/evidence-scales.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/evidence_scales_v1.md docs/evidence_scales_math.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_context_source_preflight_v1_columns.json |
    tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="" GIT_TERMINAL_PROMPT=0
cd "$repo"
python -B - "$code/scripts/run_evidence_scales.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'evidence_scales_v1.log'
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
