#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "${1:?repository required}" && pwd)"
revision="${2:?exact code revision required}"
shift 2
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
cd "$repo"
git cat-file -e "$revision^{commit}"
code="$(dirname "$repo")/XG-NID-class-query-preflight-${revision:0:12}"
if [ -e "$code" ]; then
  [ "$(git -C "$code" rev-parse HEAD)" = "$revision" ]
  [ -z "$(git -C "$code" status --porcelain --untracked-files=no)" ]
else
  git worktree add --detach "$code" "$revision"
fi
mkdir -p "$repo/tmp"
PYTHONPATH="$code/src:$code/scripts${PYTHONPATH:+:$PYTHONPATH}" \
  nohup python -u -B "$code/scripts/run_class_query_preflight.py" --repo "$repo" --publish "$@" \
  >> "$repo/tmp/class_query_preflight_v1.log" 2>&1 < /dev/null &
printf 'Preflight PID: %s\nLog: %s\n' "$!" "$repo/tmp/class_query_preflight_v1.log"
