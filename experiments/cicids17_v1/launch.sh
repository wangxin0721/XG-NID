#!/usr/bin/env bash
# Invoke via git show at the exact revision. One private directory and one receipt branch per run.
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rev=$1
mode=$2
raw=$3
shift 3
[[ $rev =~ ^[0-9a-f]{40}$ && $(git rev-parse --verify "$rev^{commit}") = "$rev" ]] || exit 2
case "$mode" in
  inventory) [[ $# == 0 ]] || exit 2 ;;
  pilot) [[ $# == 1 ]] || exit 2
         set -- --day "$1" ;;
  lock) [[ $# == 1 && $1 == --offline-window ]] || exit 2 ;;
  materialize) [[ $# == 3 && $1 == --offline-window ]] || exit 2
               set -- --offline-window --lock-dir "$2" --pin "$3" ;;
  *) exit 2 ;;
esac
base=${C17_RUNS:-$HOME/xgnid_cicids17_v1/runs}
mkdir -p "$base"
run=$(mktemp -d "$base/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
branch="codex/cicids17-receipt-$(basename "$run")"
echo "run=$run branch=$branch"
child=''
finish() {
    code=$?
    trap - EXIT INT TERM HUP
    python -B - "$run" "$rev" "$mode" "$code" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
receipt = dict(revision=sys.argv[2], mode=sys.argv[3], exit_code=int(sys.argv[4]))
f = p / 'out' / 'summary.json'
if f.is_file():
    receipt['summary'] = json.loads(f.read_text(encoding='utf-8'))
(p / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n', encoding='utf-8')
PY
    blob=$(git hash-object -w "$run/receipt.json")
    tree=$(printf '100644 blob %s\treceipt.json\n' "$blob" | git mktree)
    commit=$(git -c user.name=C17-audit -c user.email=c17-audit@localhost commit-tree "$tree" -m "$mode $rev")
    echo "receipt=$commit"
    printf 'git push origin %s:refs/heads/%s\n' "$commit" "$branch" > "$run/retry.sh"
    if ! git push origin "$commit:refs/heads/$branch"; then
        echo "Receipt pending. Retry with bash '$run/retry.sh' from this repository." >&2
        exit 75
    fi
    exit "$code"
}
stop() {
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
python -B "$run/experiments/cicids17_v1/prepare.py" "$mode" --raw "$raw" --out "$run/out" "$@" &
child=$!
wait "$child"
child=''
