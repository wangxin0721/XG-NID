#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == b367509b1d8a0197fd8f78f0bf79a6fa13e2a10d ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 6560e146b08b59877f8256a0ce623cb78ae65e82 ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/flow-edge-deviation.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/flow_edge_deviation_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
# The SSH terminal can disappear during either graph pass or GitHub publication.
python -B - "$code/scripts/launch_flow_edge_deviation.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo) / 'tmp' / 'flow_edge_deviation_v1.log'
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
