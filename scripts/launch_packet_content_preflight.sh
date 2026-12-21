#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == eb922fef98b8a143690c0130c270797220f1f423 ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == 8daefbf1c3266b6264ef17d97100269c96fe02ae ]]
if [[ ! -f "$repo/data/processed/ciciot2023_grouped_input_v1/samples.jsonl" ]]; then
    echo 'Missing grouped graph index. Start in the server XG-NID main checkout.' >&2
    exit 2
fi
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/packet-content-preflight.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/packet_content_preflight_v1.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_rolling_source_preflight_v1_cache.json \
    docs/flow_context_source_preflight_v1_columns.json | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
cd "$repo"
python -B - "$code/scripts/launch_packet_content_preflight.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'packet_content_preflight_v1.log'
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
