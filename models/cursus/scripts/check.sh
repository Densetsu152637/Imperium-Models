#!/usr/bin/env bash
# Run the regular CPU workspace checks before the disposable linked CPU witness.
set -euo pipefail
cd "$(dirname "$0")/.."
cursus_checks_started=$SECONDS
unset CURSUS_LINKED_TRIPWIRE

# Refuse loader overrides before starting the passive Python gate.
if compgen -e LD_ > /dev/null || compgen -e DYLD_ > /dev/null ||
    [[ -v GLIBC_TUNABLES || -v GCONV_PATH || -v LOCPATH || -v NLSPATH ]]; then
    printf '%s\n' 'CPU-linked witness blocked: unexpected loader settings' >&2
    exit 1
fi
/usr/bin/python3 -I -B -S scripts/check-cpu-fit-linked.py device-preflight

# Rust (Burn). rustup 1.28+ no longer installs the toolchain named by rust-toolchain.toml itself.
export CARGO_INCREMENTAL=0
if command -v rustup > /dev/null; then
    rustup show active-toolchain > /dev/null 2>&1 || rustup toolchain install
fi
# Check passive link prerequisites before compiling the ordinary workspace.
(
    unset VCPKG_INSTALLATION_ROOT
    /usr/bin/python3 -I -B -S scripts/check-cpu-fit-linked.py early-preflight
)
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
# Reserve runner cleanup time inside the existing 25-minute hosted job.
linked_remaining=$((1420 - SECONDS + cursus_checks_started))
if (( linked_remaining <= 0 )); then
    printf 'No time remains for the linked CPU-only witness.\n' >&2
    exit 1
fi
timeout --kill-after=5s "${linked_remaining}s" bash scripts/check-cpu-fit-linked.sh
