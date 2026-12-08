#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "${1:?pass the existing XG-NID repository}" && pwd)"
shift
code="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
git -C "$repo" rev-parse --git-dir >/dev/null
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) export PYTHONPATH="$(cygpath -w "$code/src");$(cygpath -w "$code/scripts")" ;;
  *) export PYTHONPATH="$code/src:$code/scripts" ;;
esac
exec "${PYTHON:-python}" -u -B "$code/scripts/run_h2_window_joint.py" --repo "$repo" "$@"

