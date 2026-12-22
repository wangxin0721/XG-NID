#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$1" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "$2^{commit}")
[[ $rev == "$2" ]]
[[ $(git -C "$repo" rev-parse "$rev^") == a4748de8046346c6fe4b5ffc052e12bc23dc93ff ]]
[[ $(git -C "$repo" rev-parse "$rev^^") == c58a32ce2789abe93ba6ee79d313925914e2b17d ]]
if [[ ! -f "$repo/data/processed/ciciot2023_grouped_input_v1/samples.jsonl" ]]; then
    echo 'Missing grouped graph index. Start in the server XG-NID main checkout.' >&2
    exit 2
fi
mkdir -p "$repo/tmp"
code=$(mktemp -d "$repo/tmp/within-structure-utility.XXXXXXXX")
git -C "$repo" archive "$rev" scripts src configs docs/within_structure_utility_v1.md \
    docs/packet_content_preflight_v1_cache.json docs/flow_rolling_source_preflight_v1_cache.json \
    docs/flow_context_source_preflight_v1_columns.json | tar -x -C "$code"
export PYTHONPATH="$code/src:$code/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 PYTHONHASHSEED=0
cd "$repo"
python -B - "$code/scripts/launch_within_structure_utility.py" "$repo" "$rev" <<'PY'
from pathlib import Path
import signal
import subprocess
import sys

script, repo, rev = sys.argv[1:]
log = Path(repo)/'tmp'/'within_structure_utility_v1.log'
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
