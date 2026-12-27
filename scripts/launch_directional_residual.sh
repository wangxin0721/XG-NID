#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 7a20cfd245b5152563e90a1539047fc9933752f8 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == d67f09218546805a8c201ab7a8de06e22382c3af ]]
umask 077
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/directional-residual.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/directional_residual_v1.md docs/directional_residual_math.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_context_source_preflight_v1_columns.json |
    tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="" GIT_TERMINAL_PROMPT=0
cd "$repo"
python -B - "$code/scripts/run_directional_residual.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'directional_residual_v1.log'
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
