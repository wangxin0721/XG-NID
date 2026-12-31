#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == d6f4cc22691d4d0aa8ba87454b77caa566d7c7ce ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 4f0d09c0cd6d08c8ed846aef2ca734c87ebf2f3e ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 GIT_TERMINAL_PROMPT=0
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/ema-swa-s42.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/ema_swa_s42_v1.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_context_source_preflight_v1_columns.json |
    tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
mkdir "$code/tmp"
export TMPDIR="$code/tmp" TORCH_HOME="$code/tmp/torch" CUDA_CACHE_PATH="$code/tmp/cuda"
cd "$code"
python -B - "$code/scripts/run_ema_swa_s42.py" "$repo" "$rev" <<'PY'
import os
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/"tmp"/"ema_swa_s42_v1.log"
signal.signal(signal.SIGHUP, signal.SIG_IGN)
os.nice(5)
with log.open("ab", buffering=0) as stream:
    worker = subprocess.Popen([sys.executable, "-B", "-u", script, repo, rev],
                              stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                              start_new_session=True)
print("GPU 1 launcher PID", worker.pid, "(check lock and progress in log)")
print("Log", log)
PY
