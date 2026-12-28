#!/usr/bin/env bash
# What CI runs: the Rust workspace on the CPU backend only. CI has no GPU or CUDA toolkit, so
# the `cuda` feature is never built here.
set -euo pipefail
cd "$(dirname "$0")/.."

# Rust (Burn). rustup 1.28+ no longer installs the toolchain named by rust-toolchain.toml itself.
export CARGO_INCREMENTAL=0
if command -v rustup > /dev/null; then
    rustup show active-toolchain > /dev/null 2>&1 || rustup toolchain install
fi
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
# Publish one exact Research replay with its successful observations.
fit_replay="$(cargo test --locked -p cursus-train --lib \
    device::tests::lifecycle::dense_reference_substitution -- --exact --show-output)"
printf '%s\n' "$fit_replay"
grep -Fq 'test result: ok. 1 passed;' <<<"$fit_replay"
grep -Fq '"record":"princeps_fit_replay_complete"' <<<"$fit_replay"
# Show the cache hit table on success without printing other tests' output.
cargo test --locked -p cursus-server --test prefix_comparison -- --show-output
cargo run --locked --quiet -p cursus-bench -- --tiny --device cpu --context 64 --new-tokens 8 \
    --repeats 1 > /dev/null
