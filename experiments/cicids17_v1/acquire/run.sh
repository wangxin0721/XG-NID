#!/usr/bin/env bash
# Run via git show REV:experiments/cicids17_v1/acquire/run.sh | bash -s -- REV ...
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GIT_TERMINAL_PROMPT=0 PYTHONNOUSERSITE=1 LC_ALL=C
rev=${1:-}
mode=${2:-}
[[ $rev =~ ^[0-9a-f]{40}$ && $(git rev-parse --verify "$rev^{commit}") = "$rev" ]] || exit 2
case "$mode" in
    preflight) [[ $# == 2 ]] || exit 2 ;;
    download) [[ $# == 3 && $3 == --offline-window ]] || {
        echo "Explicit download --offline-window required" >&2
        exit 2
    } ;;
    *) echo "Specify preflight or download --offline-window" >&2; exit 2 ;;
esac
shift 2
base=${C17_BASE:-$HOME/xgnid_cicids17_v1/acquire_v1}
[[ $base == /* || $base == [a-zA-Z]:/* ]] || { echo "Use an absolute C17_BASE" >&2; exit 2; }
mkdir -p "$base/runs"
run=$(mktemp -d "$base/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
branch="codex/cicids17-fetch-$(basename "$run")"
echo "run=$run"
echo "receipt_branch=$branch"
child=''
finish() {
    code=$?
    trap - EXIT
    trap '' INT TERM HUP
    python -B - "$run" "$rev" "$mode" "$code" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
r = dict(revision=sys.argv[2], mode=sys.argv[3], exit_code=int(sys.argv[4]))
summary = root/'summary.json'
if summary.is_file():
    r['summary'] = json.loads(summary.read_text(encoding='utf-8'))
(root/'receipt.json').write_text(json.dumps(r, indent=2, sort_keys=True)+'\n', encoding='utf-8')
PY
    # Orphan tree with exactly one aggregate file. No worktree, index or training branch operations.
    blob=$(git hash-object -w --no-filters "$run/receipt.json")
    tree=$(printf '100644 blob %s\treceipt.json\n' "$blob" | git mktree)
    commit=$(git -c user.name=C17-audit -c user.email=c17-audit@localhost commit-tree "$tree" -m "C17 acquisition $mode $rev")
    echo "receipt_commit=$commit"
    printf 'git push origin %s:refs/heads/%s\n' "$commit" "$branch" > "$run/retry.sh"
    if ! git push origin "$commit:refs/heads/$branch"; then
        echo "Receipt pending. Retry in the repository with bash '$run/retry.sh'." >&2
        exit 75
    fi
    exit "$code"
}
stop() {
    trap '' INT TERM HUP
    if [[ -n $child ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" || true
    fi
    exit "$1"
}
trap finish EXIT
trap 'stop 130' INT
trap 'stop 143' TERM
trap 'stop 129' HUP
git archive "$rev" experiments/cicids17_v1 | tar -xf - -C "$run"
export TMPDIR="$run"
launch=()
if [[ $mode == download ]]; then
    if command -v nice >/dev/null; then launch+=(nice -n 15); fi
    if command -v ionice >/dev/null; then launch+=(ionice -c 3); fi
fi
"${launch[@]}" python -B "$run/experiments/cicids17_v1/acquire/pipeline.py" \
    "$mode" "$base" "$run" "$rev" "$@" </dev/null &
child=$!
wait "$child"
child=''
