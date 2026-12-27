#!/usr/bin/env bash
# Tests affected.sh in a scratch repository. Needs git. Usage: bash affected-test.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
script="$here/affected.sh"
workflow="$here/../workflows/checks.yml"
work="$(mktemp -d)"
trap 'rm -rf "$work" "$work.out" "$work.step"' EXIT
cd "$work"
git init -q .
git config user.email t@example.com
git config user.name t
git config core.autocrlf false
out="$work.out"
mkdir -p models/emperor models/consul models/cursus experiments archive .github/scripts
cp "$script" .github/scripts/affected.sh
for f in models/emperor/a models/consul/a models/cursus/a experiments/a archive/a README.md LICENSE .github/w; do echo x > "$f"; done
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
check cursus-only '["cursus"]' affected models/cursus/a
check consul-only '["consul"]' affected models/consul/new
check emperor-and-dependent-consul '["emperor","consul"]' affected models/emperor/a
check emperor-and-cursus '["emperor","consul","cursus"]' affected models/emperor/a models/cursus/a
check outside-models-nothing '[]' affected experiments/a archive/a README.md
check tokenizer-fixture '["cursus"]' affected experiments/princeps-text/fixture/golden.json
check mixed-with-outside '["cursus"]' affected models/cursus/a experiments/a
check diffusion-only '["diffusion"]' affected models/diffusion/imperium_diffusion/api.py
check diffusion-and-cursus '["cursus","diffusion"]' affected models/diffusion/tests/test_api.py models/cursus/a
check diffusion-manifest '["diffusion"]' affected models/diffusion/pyproject.toml
check workflow-change-runs-all '["emperor","consul","cursus","diffusion"]' full .github/w
check root-file-runs-all '["emperor","consul","cursus","diffusion"]' full pyproject.toml
check new-model-runs-all '["emperor","consul","cursus","diffusion"]' full models/new/a

# Non-pull-request events and a bad range run everything.
git checkout -q -B t "$base"
for ev in push workflow_dispatch ""; do
  got="$(classify EVENT_NAME="$ev")"
  [ "$got" = 'models=["emperor","consul","cursus","diffusion"] scope=full ' ] || { echo "FAIL event '$ev': $got"; fail=1; }
done
got="$(classify EVENT_NAME=pull_request PR_BASE=bad PR_HEAD=bad)"
[ "$got" = 'models=["emperor","consul","cursus","diffusion"] scope=full ' ] || { echo "FAIL bad range: $got"; fail=1; }

# The workflow's own "Affected models" step: a release train into main is not narrowed (no
# outputs, so the matrix falls back to every model); any other pull request is.
step="$work.step"
tr -d '\r' < "$workflow" | awk '/- name: Affected models/ {s=1; next} s && /run: \|/ {r=1; next} r && !/^          / {exit} r {sub(/^          /, ""); print}' > "$step"
[ -s "$step" ] || { echo "FAIL no Affected models step in $workflow"; fail=1; }
git checkout -q -B t "$base"
echo y >> models/cursus/a
git commit -qam cursus-only
head="$(git rev-parse HEAD)"
workflow_step() { # base_ref head_ref
  : > "$work.out"
  env EVENT_NAME=pull_request BASE_REF="$1" HEAD_REF="$2" PR_BASE="$base" PR_HEAD="$head" \
    GITHUB_OUTPUT="$work.out" bash "$step" > /dev/null
  tr '\n' ' ' < "$work.out"
}
got="$(workflow_step main release/0.1.1)"
[ -z "$got" ] || { echo "FAIL release train into main is narrowed: $got"; fail=1; }
for refs in "release/0.1.1 node/x" "main node/x" "release/0.1.1 release/x"; do
  got="$(workflow_step $refs)"
  [ "$got" = 'models=["cursus"] scope=affected ' ] || { echo "FAIL pull request $refs: $got"; fail=1; }
done
exit "$fail"
