#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == ce3b83fccd0eab7d575c97c1f5f7f52962730c56 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 3302f28eca609d15b6ffa8c779def49b809ff3a4 ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/flow-edge-message.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/flow_edge_message_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B - "$code/scripts/launch_flow_edge_message.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo) / 'tmp' / 'flow_edge_message_v1.log'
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
