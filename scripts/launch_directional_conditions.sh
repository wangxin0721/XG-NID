#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == ea72ec40057a4cf0572b355b07ec3b2638cbb433 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == e6550a70d7b95e1a9dbe7abcdf7b4ee8720e4b0a ]]
umask 077
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/directional-conditions.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/directional_conditions_v1.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_context_source_preflight_v1_columns.json |
    tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 GIT_TERMINAL_PROMPT=0
cd "$repo"
python -B - "$code/scripts/run_directional_conditions.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'directional_conditions_v1.log'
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
