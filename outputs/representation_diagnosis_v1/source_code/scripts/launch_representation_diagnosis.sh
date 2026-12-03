#!/usr/bin/env bash
set -euo pipefail
xgnid_repo="${1:?repository path required}"
xgnid_revision="${2:?full code SHA required}"
shift 2
[[ "$xgnid_revision" =~ ^[0-9a-f]{40}$ ]] || { echo 'Full SHA required' >&2; exit 1; }
xgnid_repo="$(cd "$xgnid_repo" && pwd)"
xgnid_code="$(dirname "$xgnid_repo")/XG-NID-representation-diagnosis-v1-${xgnid_revision:0:12}"
cd "$xgnid_repo"
git cat-file -e "$xgnid_revision^{commit}"
if [ -e "$xgnid_code" ]; then
  [ -e "$xgnid_code/.git" ] && [ "$(git -C "$xgnid_code" rev-parse HEAD)" = "$xgnid_revision" ]
  [ -z "$(git -C "$xgnid_code" status --porcelain --untracked-files=no)" ] || { echo 'Existing code has edits' >&2; exit 1; }
else
  git worktree add --detach "$xgnid_code" "$xgnid_revision"
fi
xgnid_output="$xgnid_repo/outputs/representation_diagnosis_v1"
mkdir -p "$xgnid_repo/tmp" "$xgnid_output"
if [ -f "$xgnid_output/launcher.pid" ] && kill -0 "$(cat "$xgnid_output/launcher.pid")" 2>/dev/null; then
  echo 'Launcher still running; inspect before restarting' >&2
  exit 1
fi
nohup python -u -B "$xgnid_code/scripts/launch_representation_diagnosis.py" \
  --repo "$xgnid_repo" "$@" \
  >> "$xgnid_repo/tmp/representation_diagnosis_v1.launcher.log" 2>&1 < /dev/null &
echo $! > "$xgnid_output/launcher.pid"
echo "Launcher PID: $(cat "$xgnid_output/launcher.pid")"
echo "Log: $xgnid_output/publication/diagnosis.log"
echo "Exit receipt: $xgnid_repo/tmp/representation_diagnosis_v1.launcher_exit.json"
