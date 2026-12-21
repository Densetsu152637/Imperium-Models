#!/usr/bin/env bash
# Tests docs-only.sh in a scratch repository, with a stub `gh` that answers from canned API
# responses passed through jq, as `gh api --jq` does. Needs git and jq. Usage:
#   bash docs-only-test.sh
set -euo pipefail

# Two paths on the allow-list of docs-only.sh in this repository.
DOC=README.md
DOC2=archive/README.md

here="$(cd "$(dirname "$0")" && pwd)"
script="$here/docs-only.sh"
command -v jq > /dev/null || { echo "docs-only-test.sh needs jq" >&2; exit 2; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin" "$work/api"

cat > "$work/bin/gh" <<'STUB'
#!/usr/bin/env bash
# Stub of `gh api [--paginate] ENDPOINT --jq FILTER`, answered from $STUB_API:
# runs-<sha>.json, pulls-<sha>.json, or <name>.fail to make that call fail.
set -euo pipefail
[ "${1:-}" = api ] || { echo "stub gh: only api" >&2; exit 2; }
shift
endpoint=""
filter="."
while [ $# -gt 0 ]; do
  case "$1" in
    --paginate) ;;
    --jq) filter="$2"; shift ;;
    *) endpoint="$1" ;;
  esac
  shift
done
case "$endpoint" in
  */actions/workflows/*/runs\?head_sha=*)
    sha="${endpoint#*head_sha=}"; name="runs-${sha%%&*}"; empty='{"workflow_runs":[]}' ;;
  */commits/*/pulls)
    sha="${endpoint%/pulls}"; name="pulls-${sha##*/}"; empty='[]' ;;
  *) echo "stub gh: unexpected endpoint $endpoint" >&2; exit 2 ;;
esac
if [ -f "$STUB_API/$name.fail" ]; then
  echo "stub gh: HTTP 502" >&2
  exit 1
elif [ -f "$STUB_API/$name.json" ]; then
  jq -r "$filter" "$STUB_API/$name.json"
else
  jq -r "$filter" <<< "$empty"
fi
STUB
chmod +x "$work/bin/gh"

repo="$work/repo"
git init -q "$repo"
cd "$repo"
git config user.email test@example.invalid
git config user.name test
git config core.autocrlf false
mkdir -p "$(dirname "$DOC")" "$(dirname "$DOC2")"
echo doc > "$DOC"
echo code > build.txt
git add -A
git commit -qm base
base="$(git rev-parse HEAD)"
pr_head=abababababababababababababababababababab

# change <command...>: a commit on the base made by the command; prints its sha.
change() {
  git checkout -q --detach "$base"
  "$@"
  git add -A
  git commit -qm change
  git rev-parse HEAD
}
edit_doc() { echo more >> "$DOC"; }
delete_doc() { git rm -q "$DOC"; }
rename_doc() { git mv "$DOC" "$DOC2"; }
edit_code() { echo more >> build.txt; }
edit_diffusion_project() { mkdir -p models/diffusion; echo more > models/diffusion/pyproject.toml; }

docs="$(change edit_doc)"
deleted="$(change delete_doc)"
renamed="$(change rename_doc)"
code="$(change edit_code)"
diffusion_project="$(change edit_diffusion_project)"

# runs <sha> <status/conclusion>...: the CI workflow's runs on that commit.
runs() {
  local sha="$1" items="" run
  shift
  for run in "$@"; do
    items="$items${items:+,}{\"status\":\"${run%/*}\",\"conclusion\":$([ "${run#*/}" = none ] && echo null || echo "\"${run#*/}\"")}"
  done
  echo "{\"workflow_runs\":[$items]}" > "$work/api/runs-$sha.json"
}
# merged_pr: the base commit is the merge of a pull request whose head is $pr_head.
merged_pr() {
  echo "[{\"merged_at\":\"2026-01-01T00:00:00Z\",\"merge_commit_sha\":\"$base\",\"head\":{\"sha\":\"$pr_head\"}}]" \
    > "$work/api/pulls-$base.json"
}
reset_api() { rm -f "$work/api/"*; }

failures=0
# expect <name> <docs_only> <base_green> <event> <head or before> [after]
expect() {
  local name="$1" want="docs_only=$2 base_green=$3" event="$4" got
  : > "$work/out"
  if [ "$event" = push ]; then
    env EVENT_NAME=push PUSH_BEFORE="$5" PUSH_AFTER="$6" GITHUB_OUTPUT="$work/out" \
      GITHUB_STEP_SUMMARY="" GITHUB_REPOSITORY=owner/repo CI_WORKFLOW=ci.yml \
      STUB_API="$work/api" PATH="$work/bin:$PATH" bash "$script" > "$work/log" 2>&1 || true
  else
    env EVENT_NAME=pull_request PR_BASE="$base" PR_HEAD="$5" GITHUB_OUTPUT="$work/out" \
      GITHUB_STEP_SUMMARY="" GITHUB_REPOSITORY=owner/repo CI_WORKFLOW=ci.yml \
      STUB_API="$work/api" PATH="$work/bin:$PATH" bash "$script" > "$work/log" 2>&1 || true
  fi
  got="$(tr '\n' ' ' < "$work/out" | sed 's/ $//')"
  if [ "$got" = "$want" ]; then
    echo "ok: $name"
  else
    echo "FAIL: $name: want '$want', got '$got'"
    sed 's/^/  | /' "$work/log"
    failures=$((failures + 1))
  fi
  reset_api
}

runs "$base" completed/success
expect "allowed documentation on a green base" true true pull_request "$docs"

runs "$base" completed/failure
merged_pr; runs "$pr_head" completed/success
expect "failed base: no fallback to the pull request" true false pull_request "$docs"

runs "$base" completed/skipped
merged_pr; runs "$pr_head" completed/success
expect "skipped base run: no fallback" true false pull_request "$docs"

runs "$base" completed/cancelled
merged_pr; runs "$pr_head" completed/success
expect "cancelled base: the merged pull request decides" true true pull_request "$docs"

runs "$base" completed/cancelled
merged_pr; runs "$pr_head" completed/failure
expect "cancelled base, failed pull request" true false pull_request "$docs"

runs "$base" completed/cancelled
expect "cancelled base, no pull request" true false pull_request "$docs"

runs "$base" completed/success in_progress/none
expect "a run still in progress beside a passed one" true false pull_request "$docs"

runs "$base" queued/none
merged_pr; runs "$pr_head" completed/success
expect "pending base: the merged pull request decides" true true pull_request "$docs"

runs "$base" in_progress/none
merged_pr; runs "$pr_head" completed/success in_progress/none
expect "pending base, pending pull request" true false pull_request "$docs"

expect "no runs and no pull request" true false pull_request "$docs"

touch "$work/api/runs-$base.fail"
expect "API error" true false pull_request "$docs"

runs "$base" completed/success
expect "deleted documentation" false false pull_request "$deleted"

runs "$base" completed/success
expect "renamed documentation" false false pull_request "$renamed"

runs "$base" completed/success
expect "a file off the allow-list" false false pull_request "$code"

runs "$base" completed/success
expect "the diffusion project manifest" false false pull_request "$diffusion_project"

runs "$base" completed/success
expect "push of documentation on a green base" true true push "$base" "$docs"

runs "$base" completed/success
expect "push with no previous commit" false false push 0000000000000000000000000000000000000000 "$docs"

runs "$base" completed/success
expect "no changed files" false false pull_request "$base"

if [ "$failures" -ne 0 ]; then
  echo "$failures docs-only test(s) failed" >&2
  exit 1
fi
echo "All docs-only tests passed."
