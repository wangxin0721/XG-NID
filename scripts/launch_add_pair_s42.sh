#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 73d2d957a6a6096096485b52b1b5fbd7073d12c6 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 4721a76fa7aa23f256ce7d8e8f97a5bf7e851aac ]]
[[ $(git -C "$repo" rev-parse "$rev^^^") == b92f6899f5b74fa57e9917a46e7850c4805bde5b ]]
umask 077
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/add-pair-s42.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/add_pair_s42_v1.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_context_source_preflight_v1_columns.json |
    tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 GIT_TERMINAL_PROMPT=0
cd "$repo"
python -B - "$code/scripts/run_add_pair_s42.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'add_pair_s42_v1.log'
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
