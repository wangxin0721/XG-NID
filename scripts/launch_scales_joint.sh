#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 0c74ffc5f0887aa8759d20ef91a33171a9ec8324 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 18e009548b892c25974b6ce9fab2aef31e2dce64 ]]
umask 077
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/scales-joint.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/scales_joint_v1.md docs/evidence_scales_math.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_context_source_preflight_v1_columns.json |
    tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 GIT_TERMINAL_PROMPT=0
cd "$repo"
python -B - "$code/scripts/run_scales_joint.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'scales_joint_v1.log'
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
