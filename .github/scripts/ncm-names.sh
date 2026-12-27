#!/usr/bin/env bash
# The NCM runtime is now Cursus. Fails on a pre-rename name anywhere in the tracked files unless
# models/cursus/legacy-names.txt allows it (its header gives the format). The bracketed letters
# keep this script from matching itself.
set -euo pipefail
cd "$(dirname "$0")/../.."

list=models/cursus/legacy-names.txt
pattern='models/[n]cm|[n]cm[-_](model|server|bench|guard|sft|data)|NCM[_]'

[ -f "$list" ] || { echo "missing $list" >&2; exit 2; }
status=0
hits="$(git -c core.quotepath=false grep -I -E "$pattern" -- . ":(exclude)$list")" || status=$?
[ "$status" -le 1 ] || exit "$status"

stray="$(printf '%s\n' "$hits" | LIST="$list" awk '
  BEGIN {
    while ((getline entry < ENVIRON["LIST"]) > 0) {
      sub(/\r$/, "", entry)
      if (entry == "" || entry ~ /^#/) continue
      if (index(entry, ":")) lines[entry] = 1
      else if (entry ~ /\/$/) dirs[entry] = 1
      else files[entry] = 1
    }
  }
  {
    sub(/\r$/, "")
    if ($0 == "" || $0 in lines) next
    path = substr($0, 1, index($0, ":") - 1)
    if (path in files) next
    for (dir in dirs) if (index(path, dir) == 1) next
    print
  }
')"

old_paths="$(git ls-files -- models/[n]cm)"
if [ -n "$stray$old_paths" ]; then
  echo "pre-rename runtime names (rename them, or allow the exact line in $list):" >&2
  printf '%s\n' "$stray" "$old_paths" | sed '/^$/d' >&2
  exit 1
fi
echo "no stray pre-rename runtime names"
