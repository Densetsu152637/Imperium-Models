#!/usr/bin/env bash
# What CI runs: the Rust workspace on the CPU backend only. CI has no GPU or CUDA toolkit, so
# the `cuda` feature is never built here.
set -euo pipefail
cd "$(dirname "$0")/.."
cursus_checks_started=$SECONDS
unset CURSUS_CPU_FIT_CONTROL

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
# Generate the independently pinned synthetic producer bundle in one process.
pilot_temp="$(mktemp -d)"
pilot_name="princeps-pilot-hosted"
cleanup_pilot() {
    rm -f -- "$pilot_temp/$pilot_name/bundle.json"
    if [[ -d "$pilot_temp/$pilot_name" ]]; then
        rmdir -- "$pilot_temp/$pilot_name"
    fi
    rmdir -- "$pilot_temp"
}
trap cleanup_pilot EXIT
if ! pilot_export="$(TMPDIR="$pilot_temp" CURSUS_PILOT_SYNTHETIC_SCRATCH="$pilot_name" \
    cargo test --locked -p cursus-sft --lib pilot::tests::export::export_pilot_fixture_bundle \
    -- --ignored --exact --show-output)"; then
    printf '%s\n' "$pilot_export" >&2
    exit 1
fi
printf '%s\n' "$pilot_export"
grep -Fq 'test result: ok. 1 passed;' <<<"$pilot_export"
grep -Fq 'test pilot::tests::export::export_pilot_fixture_bundle ... ok' <<<"$pilot_export"
if ! pilot_consumer="$(TMPDIR="$pilot_temp" CURSUS_PILOT_SYNTHETIC_SCRATCH="$pilot_name" \
    cargo test --locked -p cursus-train --lib device::tests::selected::frozen_producer_selected_transaction \
    -- --ignored --exact --show-output)"; then
    printf '%s\n' "$pilot_consumer" >&2
    exit 1
fi
printf '%s\n' "$pilot_consumer"
grep -Fq 'test result: ok. 1 passed;' <<<"$pilot_consumer"
grep -Fq 'test device::tests::selected::frozen_producer_selected_transaction ... ok' <<<"$pilot_consumer"
grep -Fq '"record":"princeps_selected_arm_transaction_complete"' <<<"$pilot_consumer"
if ! draft_consumer="$(TMPDIR="$pilot_temp" CURSUS_PILOT_SYNTHETIC_SCRATCH="$pilot_name" \
    cargo test --locked -p cursus-train --lib device::tests::selected::draft::frozen_producer_draft_transaction \
    -- --ignored --exact --show-output)"; then
    printf '%s\n' "$draft_consumer" >&2
    exit 1
fi
printf '%s\n' "$draft_consumer"
grep -Fq 'test result: ok. 1 passed;' <<<"$draft_consumer"
grep -Fq 'test device::tests::selected::draft::frozen_producer_draft_transaction ... ok' <<<"$draft_consumer"
grep -Fq '"record":"princeps_selected_draft_transaction_complete"' <<<"$draft_consumer"
cleanup_pilot
trap - EXIT
# Show the cache hit table on success without printing other tests' output.
cargo test --locked -p cursus-server --test prefix_comparison -- --show-output
cargo run --locked --quiet -p cursus-bench -- --tiny --device cpu --context 64 --new-tokens 8 \
    --repeats 1 > /dev/null
# Leave runner cleanup margin within the existing 25-minute job.
cpu_fit_remaining=$((1420 - SECONDS + cursus_checks_started))
if (( cpu_fit_remaining <= 0 )); then
    printf 'No time remains for the disposable CPU FIT fault receipts.\n' >&2
    exit 1
fi
timeout --kill-after=5s "${cpu_fit_remaining}s" bash scripts/check-cpu-fit-faults.sh history
