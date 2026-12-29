#!/usr/bin/env bash
# Only invoked from Models main after the schema importer has staged its output.
set -euo pipefail

main() {
  local existing branch prefix vendor tree content remote details
  [[ $APP_REVISION =~ ^[0-9a-f]{40}$ ]]
  vendor=models/emperor/src/emperor/eval/vendor/imperium
  tree=$(git write-tree)
  content=$(git ls-tree "$tree" -- "$vendor/tools" "$vendor/prompts" | git hash-object --stdin)
  prefix="chore/emperor-contract-$content"
  branch="$prefix-$GITHUB_SHA"

  # Leave reviewers' branches untouched. Closing a proposal declines that export.
  existing=$(gh api --paginate "repos/$GITHUB_REPOSITORY/pulls?base=main&state=all&per_page=100" |
    jq -r --arg repo "$GITHUB_REPOSITORY" --arg prefix "$prefix-" '
      .[] | select(.head.repo.full_name == $repo) |
      select((.state == "open" and (.head.ref | startswith("chore/emperor-contract-"))) or
             (.merged_at == null and (.head.ref | startswith($prefix)))) | .html_url')
  if [[ -n $existing ]]; then
    printf 'Existing or declined proposal: %s\n' "$existing"
    return
  fi

  remote=$(git ls-remote origin "refs/heads/$branch")
  if [[ -z $remote ]]; then
    printf 'chore(emperor): refresh the App contract from %s\n' "$APP_REVISION" |
      git -c user.name='github-actions[bot]' \
          -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -F -
    git -c credential.helper= -c 'credential.helper=!gh auth git-credential' \
      push origin "HEAD:refs/heads/$branch"
  else
    # Recover an interrupted run only for the exact staged tree and base commit.
    details=$(gh api "repos/$GITHUB_REPOSITORY/git/commits/${remote%%[[:space:]]*}")
    jq -e --arg tree "$tree" --arg base "$GITHUB_SHA" \
      '.tree.sha == $tree and [.parents[].sha] == [$base]' <<<"$details" >/dev/null
  fi

  gh pr create --repo "$GITHUB_REPOSITORY" --base main --head "$branch" \
    --title 'chore(emperor): refresh the Imperium App evaluation contract' --body-file - <<EOF
Import tools and prompts from https://github.com/Densetsu152637/Imperium-App/commit/$APP_REVISION.

Review tool inventory, parameter compatibility and prompt changes before merging.
Emperor contract tests and the evaluation dry run must pass. Resolve any mismatch
in the consumer before accepting this snapshot.
EOF
}

main
