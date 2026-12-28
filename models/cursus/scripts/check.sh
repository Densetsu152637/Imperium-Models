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
# Temporary hosted sensitivity controls for the isolated validation branch.
(
    contract_dir="$(mktemp -d "$pilot_temp/contracts.XXXXXX")"
    contract_log="$contract_dir/output"
    trap 'rm -f -- "$contract_dir/original" "$contract_log"; rmdir -- "$contract_dir"' EXIT

    with_contract_source() (
        # The subshell keeps its source path available to the EXIT trap.
        contract_source="$1"
        shift
        cp -- "$contract_source" "$contract_dir/original"
        trap 'cp -- "$contract_dir/original" "$contract_source" &&
            cmp -s -- "$contract_dir/original" "$contract_source" || exit 1' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        "$@"
    )

    replace_contract_literals() {
        python3 -I - "$contract_source" "$@" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1])
literals = sys.argv[2:]
if not literals or len(literals) % 2:
    raise SystemExit("invalid contract replacement")
contents = source.read_bytes()
for before, after in zip(literals[::2], literals[1::2]):
    before, after = before.encode(), after.encode()
    if contents.count(before) != 1:
        raise SystemExit("contract source match is not unique")
    contents = contents.replace(before, after)
source.write_bytes(contents)
PY
    }

    run_contract_failure() {
        local status
        if CARGO_TERM_COLOR=never RUST_BACKTRACE=0 "$@" > "$contract_log" 2>&1; then
            printf '%s\n' 'contract mutation unexpectedly passed' >&2
            return 1
        else
            status=$?
        fi
        if [[ "$status" != 101 ]]; then
            printf '%s\n' 'contract command did not return Cargo failure' >&2
            return 1
        fi
    }

    require_contract_panic() {
        python3 -I - "$contract_log" "$@" <<'PY'
from pathlib import Path
import re
import sys

log, case, location, reason = sys.argv[1:]
lines = Path(log).read_text(errors="replace").splitlines()
summary = r"test result: FAILED\. 0 passed; 1 failed; 0 ignored; 0 measured; \d+ filtered out; finished in .+"
panic = rf"thread '{re.escape(case)}'(?: \(\d+\))? panicked at {re.escape(location)}:\d+:"
panics = [
    i for i, line in enumerate(lines)
    if re.match(r"thread '[^']+'(?: \(\d+\))? panicked at ", line)
]
if (
    lines.count("running 1 test") != 1
    or lines.count(f"test {case} ... FAILED") != 1
    or sum(bool(re.fullmatch(summary, line)) for line in lines) != 1
    or len(panics) != 1
    or not re.fullmatch(panic, lines[panics[0]])
    or not re.match(reason, " ".join(" ".join(lines[panics[0] + 1:panics[0] + 4]).split()))
    or any(
        re.match(r"error(?:\[[^\]]+\])?:", line)
        and not line.startswith("error: test failed, to rerun pass ")
        for line in lines
    )
):
    raise SystemExit(f"unexpected hosted diagnostic for {case}")
PY
    }

    header_literal_control() {
        replace_contract_literals 'pub struct Header {' $'#[non_exhaustive]\npub struct Header {'
        run_contract_failure cargo check --offline --locked -p cursus-train \
            --test published_literals --message-format=json
        python3 -I - "$contract_log" <<'PY'
import json
from pathlib import Path
import sys

lines = Path(sys.argv[1]).read_text(errors="replace").splitlines()
events = [json.loads(line) for line in lines if line.startswith("{")]
errors = [
    entry for entry in events
    if entry.get("reason") == "compiler-message" and entry["message"]["level"] == "error"
]
if len(errors) != 1:
    raise SystemExit("expected exactly one compiler diagnostic")
error = errors[0]
diagnostic = error["message"]
expected_cargo_error = (
    "error: could not compile " + chr(96) + "cursus-train" + chr(96)
    + ' (test "published_literals") due to 1 previous error'
)
if (
    error["target"]["name"] != "published_literals"
    or error["target"]["kind"] != ["test"]
    or (diagnostic["code"] or {}).get("code") != "E0639"
    or not any(
        span["is_primary"]
        and span["file_name"] == "crates/cursus-train/tests/published_literals.rs"
        and span["line_start"] == 13
        for span in diagnostic["spans"]
    )
    or any(line.startswith("error:") and line != expected_cargo_error for line in lines)
):
    raise SystemExit("unexpected public Header literal diagnostic")
PY
    }

    journal_allowance_control() {
        local test_case=checkpoint::journal::tests::scheduled_draft_allowance_covers_widest_escaped_receipt
        replace_contract_literals \
            'const ROW_ALLOWANCE: usize = 2_048;' 'const ROW_ALLOWANCE: usize = 128;' \
            'const SAMPLE_ALLOWANCE: usize = 128;' 'const SAMPLE_ALLOWANCE: usize = 32;'
        run_contract_failure cargo test --offline --locked -p cursus-train --lib \
            "$test_case" -- --exact --show-output
        require_contract_panic "$test_case" 'crates/cursus-train/src/checkpoint/journal.rs:675' \
            '^widest selected draft row uses [0-9]+ bytes(?: |$)'
    }

    frozen_contract_test() {
        local test_case=device::tests::selected::draft::frozen_producer_draft_transaction
        run_contract_failure env TMPDIR="$pilot_temp" CURSUS_PILOT_SYNTHETIC_SCRATCH="$pilot_name" \
            cargo test --offline --locked -p cursus-train --lib \
            "$test_case" -- --ignored --exact --show-output
        require_contract_panic "$test_case" "$@"
    }

    missing_receipt_control() {
        replace_contract_literals '        self.draft_attempts.get(&sequence)' \
            $'        let _ = sequence;\n        None'
        frozen_contract_test 'crates/cursus-train/src/device/tests/selected/draft.rs:114' \
            '^called \x60Option::unwrap\(\)\x60 on a \x60None\x60 value(?: |$)'
    }

    replay_bound_control() {
        replace_contract_literals \
            '        let replay = MemoryLedger::calculate(arm, 1, tokens)?.activations;' \
            '        let replay = MemoryLedger::calculate(arm, 1, tokens)?.activations - 1;'
        frozen_contract_test 'crates/cursus-train/src/device/tests/selected/draft.rs:288' \
            '^assertion failed:\s*matches!\(\s*case\.launch\(&auth, &fit, &path, false\),\s*Err\(\s*Error::Admission\("simultaneous peak and reserve exceed live limits"\)\s*\)\s*\)'
    }

    with_contract_source crates/cursus-train/src/checkpoint.rs header_literal_control
    printf '%s\n' 'opt_contract_header_literal_e0639'
    with_contract_source crates/cursus-train/src/checkpoint/journal.rs journal_allowance_control
    printf '%s\n' 'opt_contract_widest_escaped_receipt_refused'
    with_contract_source crates/cursus-train/src/trainer.rs missing_receipt_control
    printf '%s\n' 'opt_contract_frozen_missing_receipt_refused'
    with_contract_source crates/cursus-train/src/optional/draft/pilot.rs replay_bound_control
    printf '%s\n' 'opt_contract_frozen_short_host_regression_caught'
)
cleanup_pilot
trap - EXIT
# Show the cache hit table on success without printing other tests' output.
cargo test --locked -p cursus-server --test prefix_comparison -- --show-output
cargo run --locked --quiet -p cursus-bench -- --tiny --device cpu --context 64 --new-tokens 8 \
    --repeats 1 > /dev/null

printf '%s\n' 'opt_contract_all_four_controls_caught'
exit 1
