#!/usr/bin/env bash
set -eo pipefail
if [[ ${CONDA_DEFAULT_ENV:-} != wx ]]; then
  . "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate wx
fi
set -u
repo=$(git rev-parse --show-toplevel)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
base_rev=e6bb6bcdfda3923a7253c0002f1a348eb4b0f161
protocol=b7a7fa38b51d6ed14d4b70823cf794ca3d602895
prereq=0d482a118335e9fb901819803c9ce8db46211057
root="$repo/tmp/h2-window-joint-v2"
base="$root/base-$base_rev"
mkdir -p "$root"
exec 9>"$root/install.lock"
flock 9
if [[ ! -e "$base" && ! -L "$base" ]]; then
  if ! git -C "$repo" cat-file -e "$base_rev^{commit}" 2>/dev/null; then
    git -C "$repo" cat-file -e "$prereq^{commit}" 2>/dev/null ||
      git -C "$repo" fetch --no-tags origin codex/h1-h2-evidence-v1
    git -C "$repo" cat-file -e "$prereq^{commit}"
  fi
  stage=$(mktemp -d "$root/import.XXXXXXXX")
  git init --quiet "$stage/base"
  if git -C "$repo" cat-file -e "$base_rev^{commit}" 2>/dev/null; then
    git -C "$stage/base" fetch --quiet --no-tags --depth=3 "$repo" "$base_rev"
  else
    git -C "$stage/base" fetch --quiet --no-tags --depth=1 "$repo" "$prereq:refs/heads/h2-bundle-base"
    bundle="$here/pinned-v1.bundle"
    printf '%s  %s\n' '365fc3bb2d390575b7a8bdf06eb834a2c1c848fe283c11383cf0299eb2adaadc' "$bundle" | sha256sum -c -
    git -C "$stage/base" bundle verify "$bundle"
    git -C "$stage/base" bundle unbundle "$bundle" >/dev/null
  fi
  test "$(git -C "$stage/base" rev-parse "$base_rev^")" = "$protocol"
  test "$(git -C "$stage/base" rev-parse "$protocol^")" = "$prereq"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$stage/base" sparse-checkout set --cone configs scripts src
  GIT_LFS_SKIP_SMUDGE=1 git -C "$stage/base" checkout --quiet --detach "$base_rev"
  mv -- "$stage/base" "$base"
  rmdir -- "$stage"
fi
flock -u 9
exec 9>&-
unset PYTHONPATH PYTHONOPTIMIZE
exec python -B -u "$here/preflight.py" --repo "$repo" --base "$base"
