#!/usr/bin/env bash
# Static checks for the Emperor and Consul harnesses: Ratio's checker (parse, names, types and
# taint) over both packages, with no errors and no warnings allowed. Running the harnesses waits
# for Imperium's RatioHost; until then this is their gate.
#
# RATIO names the ratio binary (default: `ratio` on PATH). It must be built from the Ratio commit
# in harnesses/RATIO_REV:
#   cargo install --git https://github.com/Densetsu152637/Ratio --rev "$(cat harnesses/RATIO_REV)" ratio-cli
set -euo pipefail
cd "$(dirname "$0")/.."

RATIO="${RATIO:-ratio}"
DRAFT="0.23"

version="$("$RATIO" --version)"
echo "$version"
case "$version" in
  *"spec draft $DRAFT"*) ;;
  *) echo "error: these harnesses are checked against Ratio spec draft $DRAFT (harnesses/RATIO_REV)" >&2; exit 1 ;;
esac

out="$("$RATIO" check consul emperor aedile apparitor quaestor driver/drive 2>&1)" || { echo "$out"; exit 1; }
echo "$out"
case "$out" in
  *": 0 errors, 0 warnings"*) ;;
  *) echo "error: warnings are not allowed in the harnesses" >&2; exit 1 ;;
esac

# Run the harnesses on Ratio's scripted host (the Rust driver, pinned to the same Ratio commit).
if command -v cargo >/dev/null 2>&1; then
  cargo test --quiet --locked --manifest-path driver/Cargo.toml
else
  echo "error: cargo not found: the scripted-host tests cannot run" >&2; exit 1
fi
