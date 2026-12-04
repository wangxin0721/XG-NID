#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "${1:?repository required}" && pwd)"
revision="${2:?exact code revision required}"
shift 2
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
cd "$repo"
git cat-file -e "$revision^{commit}"
code="$(dirname "$repo")/XG-NID-interlayer-exchange-v1-${revision:0:12}"
if [ -e "$code" ]; then
  [ "$(git -C "$code" rev-parse HEAD)" = "$revision" ]
  [ -z "$(git -C "$code" status --porcelain --untracked-files=no)" ]
else
  git worktree add --detach "$code" "$revision"
fi
run_name=interlayer_exchange_v1_r1
for argument in "$@"; do
  if [[ "$argument" == --extend-200 ]]; then
    run_name=interlayer_exchange_200_v1
  fi
done
output="$repo/outputs/$run_name"
mkdir -p "$repo/tmp" "$output"
if [ -f "$output/launcher.pid" ] && kill -0 "$(cat "$output/launcher.pid")" 2>/dev/null; then
  echo 'An interlayer exchange launcher is still running' >&2
  exit 1
fi
nohup python -u -B "$code/scripts/launch_interlayer_exchange.py" --repo "$repo" "$@" \
  >> "$repo/tmp/$run_name.launcher.log" 2>&1 < /dev/null &
echo $! > "$output/launcher.pid"
echo "Launcher PID: $(cat "$output/launcher.pid")"
echo "Training log: $output/publication/training.log"
echo "Launcher log: $repo/tmp/$run_name.launcher.log"
