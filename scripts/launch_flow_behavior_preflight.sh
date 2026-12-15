#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 0f25fce7e2a07571559204b1c78ac3671ea8a2a2 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 32ea814050470e139c84d8151358fef8c90ed537 ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/flow-behavior.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/flow_behavior_preflight_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
# The SSH terminal can disappear during either graph pass or GitHub publication.
python -B - "$code/scripts/launch_flow_behavior_preflight.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo) / 'tmp' / 'flow_behavior_preflight_v1.log'
signal.signal(signal.SIGHUP, signal.SIG_IGN)
with log.open('ab', buffering=0) as stream:
    worker = subprocess.Popen(
        [sys.executable, '-B', '-u', script, repo, rev],
        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print('Preflight PID:', worker.pid)
print('Log:', log)
PY
