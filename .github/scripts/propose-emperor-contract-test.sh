#!/usr/bin/env bash
# Exercise publication against a local origin with a stubbed GitHub CLI.
set -euo pipefail

script="$PWD/.github/scripts/propose-emperor-contract.sh"
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
export sandbox
export GITHUB_REPOSITORY=example/models
export APP_REVISION=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb

gh() {
  case "$1 $2" in
    'api --paginate') cat "$sandbox/pulls.json" ;;
    'pr create')
      cat >"$sandbox/body"
      printf 'created\n' >>"$sandbox/requests"
      ;;
    *) printf 'Unexpected API request\n' >&2; return 1 ;;
  esac
}
export -f gh

git init -q --bare "$sandbox/remote.git"
git init -q -b main "$sandbox/models"
cd "$sandbox/models"
git remote add origin "$sandbox/remote.git"
git -c user.name=fixture -c user.email=fixture@example.invalid commit -q --allow-empty -m base
GITHUB_SHA=$(git rev-parse HEAD)
export GITHUB_SHA
vendor=models/emperor/src/emperor/eval/vendor/imperium
mkdir -p "$vendor/tools" "$vendor/prompts"
printf 'fixture\n' >"$vendor/prompts/sample.md"
git add -- "$vendor"
printf '[]\n' >"$sandbox/pulls.json"
bash "$script"
grep -Fq "$APP_REVISION" "$sandbox/body"
branch=$(git ls-remote --heads origin | cut -f2 | sed 's|^refs/heads/||')
[[ $branch == chore/emperor-contract-* ]]

# The same reviewed export must not generate a second PR after rejection.
jq -n --arg repo "$GITHUB_REPOSITORY" --arg branch "$branch" \
  '[{state:"closed",html_url:"example",head:{repo:{full_name:$repo},ref:$branch}}]' \
  >"$sandbox/pulls.json"
bash "$script"

# A newer export must leave an open review alone.
printf 'different\n' >"$vendor/prompts/sample.md"
git add -- "$vendor"
jq '.[0].state="open"' "$sandbox/pulls.json" >"$sandbox/next"
mv "$sandbox/next" "$sandbox/pulls.json"
bash "$script"
[[ $(wc -l <"$sandbox/requests") == 1 ]]
