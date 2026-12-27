#!/usr/bin/env bash
# Which model checks a pull request affects. Writes to $GITHUB_OUTPUT:
#
#   models  a JSON array of the model folders whose checks run, for the job matrix: [] runs none
#   scope   `affected` when the list was narrowed, `full` when every model runs
#
# Only a pull request is narrowed. A push (main, train/**), a manual run, an unknown event or any
# error runs every model, and checks.yml does not call this script for a release train into main:
# those full runs are the merge evidence, the narrowed run is a fast approximation. A path this
# script cannot place runs every model.
#
#   models/emperor/**  emperor, and consul (which depends on the emperor package)
#   models/consul/**   consul
#   models/cursus/**   cursus
#   models/diffusion/**  diffusion
#   experiments/princeps-text/fixture/**
#                      cursus: a cursus-data test reads these files
#   the rest of experiments/**, archive/**, README.md, LICENSE
#                      no model: no model check reads them (the documentation fast path still
#                      decides whether the checks are skipped on its own allow-list). The
#                      `changes` job runs the experiments/models-eot tests itself.
#   anything else      every model: .github/, root files, a new model folder
#
# On a pull request the workflow runs this script as it is at the base revision, so a pull request
# cannot change its own classification. affected-test.sh is its test.
#
# Environment: EVENT_NAME, PR_BASE, PR_HEAD. Needs the full history (fetch-depth: 0).
set -uo pipefail

ALL='["emperor","consul","cursus","diffusion"]'
out="${GITHUB_OUTPUT:-/dev/stdout}"
models="$ALL"
scope=full
finish() {
  printf 'models=%s\nscope=%s\n' "$models" "$scope" >> "$out"
  echo "models=$models scope=$scope"
}
trap finish EXIT

is_sha() { [[ "$1" =~ ^[0-9a-f]{40}$ ]] && [[ "$1" =~ [1-9a-f] ]]; }

[ "${EVENT_NAME:-}" = pull_request ] || { echo "event ${EVENT_NAME:-unknown}: every model"; exit 0; }
is_sha "${PR_BASE:-}" && is_sha "${PR_HEAD:-}" || { echo "no usable pull request range"; exit 0; }
base="$(git merge-base "$PR_BASE" "$PR_HEAD")" && is_sha "$base" || { echo "no merge base"; exit 0; }
# --no-renames lists both sides of a rename, so a file moved out of a model still counts for it.
changes="$(git -c core.quotepath=true diff --no-renames --name-only "$base" "$PR_HEAD")" \
  || { echo "git diff failed"; exit 0; }
[ -n "$changes" ] || { echo "no changed files: every model"; exit 0; }

emperor=false consul=false cursus=false diffusion=false
while IFS= read -r path; do
  case "$path" in
    models/emperor/*) emperor=true; consul=true ;;
    models/consul/*) consul=true ;;
    models/cursus/*) cursus=true ;;
    models/diffusion/*) diffusion=true ;;
    experiments/princeps-text/fixture/*) cursus=true ;; # read by a cursus-data test
    experiments/*|archive/*|README.md|LICENSE) ;;
    *) echo "$path: not placed, every model"; exit 0 ;;
  esac
done <<< "$changes"

list=()
[ "$emperor" = true ] && list+=('"emperor"')
[ "$consul" = true ] && list+=('"consul"')
[ "$cursus" = true ] && list+=('"cursus"')
[ "$diffusion" = true ] && list+=('"diffusion"')
models="[$(IFS=,; echo "${list[*]-}")]"
scope=affected
