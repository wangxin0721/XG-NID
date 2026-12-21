#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 0588515cdaae265e739a19d6420c9a263427254b ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 628e5349613a65eb550b916f16cb187cb37a82f1 ]]
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/flow-first-edge-preflight.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/flow_first_edge_preflight_v1.md | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B - "$code/scripts/launch_flow_first_edge_preflight.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'flow_first_edge_preflight_v1.log'
signal.signal(signal.SIGHUP, signal.SIG_IGN)
with log.open('ab', buffering=0) as stream:
    worker = subprocess.Popen(
        [sys.executable,'-B','-u',script,repo,rev],
        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print('Preflight PID:',worker.pid)
print('Log:',log)
PY
