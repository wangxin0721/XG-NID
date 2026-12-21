#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == 365a7c621c24704f872f6c6f924fab9f6713e1a2 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == ac6f1502aba296d287ad08250f016670de4e4293 ]]
if [[ ! -f "$repo/data/processed/ciciot2023_grouped_input_v1/samples.jsonl" ]]; then
    echo 'Missing grouped graph index. Start in the server XG-NID main checkout.' >&2
    exit 2
fi
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/short-payload-preflight.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/short_payload_preflight_v1.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_rolling_source_preflight_v1_cache.json \
    docs/flow_context_source_preflight_v1_columns.json | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B - "$code/scripts/launch_short_payload_preflight.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'short_payload_preflight_v1.log'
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
