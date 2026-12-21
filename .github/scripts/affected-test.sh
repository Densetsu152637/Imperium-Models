#!/usr/bin/env bash
# Tests affected.sh in a scratch repository. Needs git. Usage: bash affected-test.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
script="$here/affected.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work" "$work.out"' EXIT
cd "$work"
git init -q .
git config user.email t@example.com
git config user.name t
git config core.autocrlf false
out="$work.out"
mkdir -p models/emperor models/consul models/ncm experiments archive .github
for f in models/emperor/a models/consul/a models/ncm/a experiments/a archive/a README.md LICENSE .github/w; do echo x > "$f"; done
git add -A; git commit -qm base
base="$(git rev-parse HEAD)"

fail=0
# classify: runs the script with the given environment and prints its two outputs on one line.
classify() {
  : > "$work.out"
  env "$@" GITHUB_OUTPUT="$work.out" bash "$script" > /dev/null
  tr '
' ' ' < "$work.out"
}
# check NAME EXPECTED_MODELS EXPECTED_SCOPE PATH... : change the paths on a branch off base and classify.
check() {
  local name="$1" want_models="$2" want_scope="$3"; shift 3
  git checkout -q -B t "$base"
  for p in "$@"; do mkdir -p "$(dirname "$p")"; echo "$RANDOM" > "$p"; done
  git add -A; git commit -qm change
  local got
  got="$(classify EVENT_NAME=pull_request PR_BASE="$base" PR_HEAD="$(git rev-parse HEAD)")"
  if [ "$got" != "models=$want_models scope=$want_scope " ]; then
    echo "FAIL $name: got '$got', want 'models=$want_models scope=$want_scope'"; fail=1
  else
    echo "ok   $name"
  fi
}
check ncm-only '["ncm"]' affected models/ncm/a
check consul-only '["consul"]' affected models/consul/new
check emperor-and-dependent-consul '["emperor","consul"]' affected models/emperor/a
check emperor-and-ncm '["emperor","consul","ncm"]' affected models/emperor/a models/ncm/a
check outside-models-nothing '[]' affected experiments/a archive/a README.md
check mixed-with-outside '["ncm"]' affected models/ncm/a experiments/a
check diffusion-only '["diffusion"]' affected models/diffusion/imperium_diffusion/api.py
check diffusion-and-ncm '["ncm","diffusion"]' affected models/diffusion/tests/test_api.py models/ncm/a
check diffusion-manifest '["diffusion"]' affected models/diffusion/pyproject.toml
check workflow-change-runs-all '["emperor","consul","ncm","diffusion"]' full .github/w
check root-file-runs-all '["emperor","consul","ncm","diffusion"]' full pyproject.toml
check new-model-runs-all '["emperor","consul","ncm","diffusion"]' full models/new/a

# Non-pull-request events and a bad range run everything.
git checkout -q -B t "$base"
for ev in push workflow_dispatch ""; do
  got="$(classify EVENT_NAME="$ev")"
  [ "$got" = 'models=["emperor","consul","ncm","diffusion"] scope=full ' ] || { echo "FAIL event '$ev': $got"; fail=1; }
done
got="$(classify EVENT_NAME=pull_request PR_BASE=bad PR_HEAD=bad)"
[ "$got" = 'models=["emperor","consul","ncm","diffusion"] scope=full ' ] || { echo "FAIL bad range: $got"; fail=1; }
exit "$fail"
