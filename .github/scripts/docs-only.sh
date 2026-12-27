#!/usr/bin/env bash
# The documentation fast path of CI. Decides two things for the change being checked and
# writes them to $GITHUB_OUTPUT as `true` or `false`:
#
#   docs_only   every changed file was added or modified (not deleted, renamed or retyped)
#               and is on ALLOW below: documentation that no build, test or embed reads.
#   base_green  the main CI workflow (CI_WORKFLOW, a workflow file name) passed on the base
#               commit (the merge base of a pull request, or the commit before a push). Only
#               when no run on the base has finished, or every finished one was cancelled,
#               does the final head of the merged pull request that produced the base decide.
#
# The heavy jobs skip only when both are true. Anything this script cannot determine (an
# unknown event, a missing commit, an API error, no CI run, an empty diff) leaves the value
# false. An EXIT trap writes both values however the script ends, so an error after
# docs_only is known still leaves base_green false; if the step is killed before the trap
# runs, both outputs are empty. Every one of these runs the full CI.
#
# On pull requests the workflow runs this script as it is at the base revision, so a pull
# request cannot change its own classification. docs-only-test.sh is its test.
#
# Environment: EVENT_NAME, PR_BASE, PR_HEAD, PUSH_BEFORE, PUSH_AFTER, CI_WORKFLOW,
# GITHUB_REPOSITORY and GH_TOKEN (actions: read, pull-requests: read). Needs the full history
# (fetch-depth: 0).
set -uo pipefail

# Documentation only, anchored extended regular expressions over repository paths. Keep this
# list conservative: a path belongs here only if nothing compiled, tested, packaged or
# embedded reads it (check with `git grep` for include_str!, include_bytes! and file reads).
# Never models/emperor/README.md or models/consul/README.md (each pyproject.toml packages its
# README), prompts under src/ or anything under tests/.
ALLOW=(
  '^README\.md$'
  '^archive/README\.md$'
  '^experiments/.+\.md$'
  '^models/[^/]+/docs/.+\.md$'
  '^models/cursus/README\.md$'
  '^models/cursus/server/README\.md$'
)

out="${GITHUB_OUTPUT:-/dev/stdout}"
docs_only=false
base_green=false
finish() {
  printf 'docs_only=%s\nbase_green=%s\n' "$docs_only" "$base_green" >> "$out"
  echo "docs_only=$docs_only base_green=$base_green"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    {
      echo "### Documentation fast path"
      echo
      echo "- documentation only: $docs_only"
      echo "- base commit green: $base_green${base:+ (\`$base\`)}"
      if [ "$docs_only" = true ] && [ "$base_green" = true ]; then
        echo "- heavy jobs skipped"
      else
        echo "- full CI"
      fi
    } >> "$GITHUB_STEP_SUMMARY"
  fi
}
trap finish EXIT

is_sha() { [[ "$1" =~ ^[0-9a-f]{40}$ ]] && [[ "$1" =~ [1-9a-f] ]]; }

base=""
head=""
case "${EVENT_NAME:-}" in
  pull_request)
    is_sha "${PR_BASE:-}" && is_sha "${PR_HEAD:-}" || { echo "no usable pull request range"; exit 0; }
    base="$(git merge-base "$PR_BASE" "$PR_HEAD")" || { echo "no merge base"; base=""; exit 0; }
    head="$PR_HEAD" ;;
  push)
    is_sha "${PUSH_BEFORE:-}" && is_sha "${PUSH_AFTER:-}" || { echo "no usable push range"; exit 0; }
    base="$(git merge-base "$PUSH_BEFORE" "$PUSH_AFTER")" || { echo "no merge base"; base=""; exit 0; }
    head="$PUSH_AFTER" ;;
  *)
    echo "event ${EVENT_NAME:-unknown}: no fast path"; exit 0 ;;
esac
is_sha "$base" || { echo "bad merge base"; base=""; exit 0; }

# Changed files. --no-renames shows a rename as a delete and an add, and quotepath leaves
# unusual names quoted, so neither can match the allow-list.
changes="$(git -c core.quotepath=true diff --no-renames --name-status "$base" "$head")" \
  || { echo "git diff failed"; exit 0; }
if [ -z "$changes" ]; then
  echo "no changed files"
  exit 0
fi
all_docs=true
while IFS=$'\t' read -r status path; do
  ok=false
  if [ "$status" = A ] || [ "$status" = M ]; then
    for re in "${ALLOW[@]}"; do
      if [[ "$path" =~ $re ]]; then ok=true; break; fi
    done
  fi
  echo "$status $path: $([ "$ok" = true ] && echo documentation || echo not documentation)"
  [ "$ok" = true ] || all_docs=false
done <<< "$changes"
docs_only="$all_docs"
[ "$docs_only" = true ] || exit 0

# The base commit's CI on GitHub: only this repository's main CI workflow, so informational
# checks never force a full run. workflow_state returns
#   0  green: a run completed with success, and every other run completed (cancelled or
#      success);
#   1  not green, finally: a run completed with any other conclusion (failure, timed out,
#      skipped and so on), or the API could not be read;
#   2  undecided: a run has not finished, or no run exists, or every finished run was
#      cancelled; only then may the merged pull request decide.
workflow_state() {
  local sha="$1" verdicts verdict success=false pending=false
  verdicts="$(gh api --paginate "repos/$GITHUB_REPOSITORY/actions/workflows/$CI_WORKFLOW/runs?head_sha=$sha&per_page=100" \
    --jq '.workflow_runs[] | "\(.status)/\(.conclusion // "none")"')" \
    || { echo "cannot read the $CI_WORKFLOW runs of $sha"; return 1; }
  while IFS= read -r verdict; do
    case "$verdict" in
      "") ;;
      completed/success) success=true ;;
      completed/cancelled) ;;
      completed/*) echo "$CI_WORKFLOW on $sha: $verdict"; return 1 ;;
      *) pending=true ;;
    esac
  done <<< "$verdicts"
  if [ "$pending" = true ]; then
    echo "$CI_WORKFLOW on $sha: a run has not finished"
    return 2
  fi
  if [ "$success" = true ]; then
    return 0
  fi
  echo "$CI_WORKFLOW on $sha: no run, or only cancelled runs"
  return 2
}

[ -n "${CI_WORKFLOW:-}" ] || { echo "CI_WORKFLOW is not set"; exit 0; }
workflow_state "$base"
case $? in
  0) echo "$CI_WORKFLOW passed on $base"; base_green=true; exit 0 ;;
  2) ;;
  *) exit 0 ;;
esac
# Undecided: the base may be the merge of a pull request whose own CI passed (pushes to the
# default branch can cancel one another's runs). Judge that pull request's final head.
pr_head="$(gh api "repos/$GITHUB_REPOSITORY/commits/$base/pulls" \
  --jq "[.[] | select(.merged_at != null and .merge_commit_sha == \"$base\")] | if length == 1 then .[0].head.sha else empty end")" \
  || { echo "cannot read the pull requests of $base"; exit 0; }
if ! is_sha "$pr_head"; then
  echo "no merged pull request produced $base"
  exit 0
fi
if workflow_state "$pr_head"; then
  echo "$CI_WORKFLOW passed on $pr_head, the head of the pull request merged as $base"
  base_green=true
fi
