#!/usr/bin/env bash
# Disposable hosted negatives and their exact restored Flex cases.
set -euo pipefail
cd "$(dirname "$0")/.."
unset CURSUS_LIFECYCLE_FAULT CURSUS_LIFECYCLE_CHILD

test_bin="$(cargo test --locked -p cursus-server --lib --no-run --message-format=json |
    python3 -c '
import json
import sys

executables = []
for line in sys.stdin:
    record = json.loads(line)
    if (record.get("reason") == "compiler-artifact"
            and record["target"]["name"] == "cursus_server"
            and record["profile"]["test"]
            and record.get("executable")):
        executables.append(record["executable"])
if len(executables) != 1:
    sys.exit("expected exactly one cursus-server library test executable")
print(executables[0])
')"
test -x "$test_bin"
read -r test_digest _ < <(sha256sum < "$test_bin")
printf 'lifecycle library test SHA256 %s\n' "$test_digest"

supervisor=engine::offload::tests::terminal::startup_guard_stream_guard_and_typed_model_loss_exit_88

restored() {
    local selector="$1" output child
    printf 'lifecycle restored selector=%s\n' "$selector"
    if ! output="$(timeout --kill-after=5s 95s "$test_bin" --exact "$selector" --nocapture 2>&1)"; then
        printf '%s\n' "$output" >&2
        return 1
    fi
    printf '%s\n' "$output"
    grep -Fq 'test result: ok. 1 passed; 0 failed;' <<< "$output"
    if [[ "$selector" == "$supervisor" ]]; then
        for child in child_startup_guard_loss child_stream_guard_loss child_typed_model_loss; do
            grep -Fxq "lifecycle child started: $child" <<< "$output"
            grep -Fxq "lifecycle child cleaned: $child exit=88" <<< "$output"
        done
        [[ "$(grep -Fxc 'lifecycle terminal dispatcher: 88' <<< "$output")" == 3 ]]
    fi
}

negative() {
    local selector="$1" fault="$2" expected="$3" child="${4-}" output status
    printf 'lifecycle fault selector=%s fault=%s child=%s\n' "$selector" "$fault" "$child"
    if output="$(CURSUS_LIFECYCLE_FAULT="$fault" CURSUS_LIFECYCLE_CHILD="$child" \
        timeout --kill-after=5s 95s "$test_bin" --exact "$selector" --nocapture 2>&1)"; then
        status=0
    else
        status=$?
    fi
    printf '%s\n' "$output"
    if [[ "$status" != 101 ]]; then
        printf 'lifecycle fault %s expected exit 101, observed %s\n' "$fault" "$status" >&2
        return 1
    fi
    grep -Fq 'test result: FAILED. 0 passed; 1 failed;' <<< "$output"
    grep -Fq -- "$expected" <<< "$output"
    if [[ -n "$child" ]]; then
        grep -Fxq "lifecycle child started: $child" <<< "$output"
        grep -Fq "$child did not exit 88" <<< "$output"
        grep -Fq 'left: Some(101)' <<< "$output"
    elif [[ "$fault" == omit-child-cleanup ]]; then
        grep -Fxq 'lifecycle child started: child_startup_guard_loss' <<< "$output"
        grep -Fxq 'lifecycle terminal dispatcher: 88' <<< "$output"
    fi
    printf 'lifecycle discriminator observed fault=%s expected=%s\n' "$fault" "$expected"
    restored "$selector"
}

cases=engine::offload::tests
negative "$cases::seeded_chat_and_stream_match_across_projection_modes" \
    extra-projection "only selected readout rows may be projected"
negative "$cases::prefix_hits_are_exact_and_private_to_an_explicit_trusted_scope" \
    prefix-identity "different prompt reused a row"
negative "$cases::prefix_hits_are_exact_and_private_to_an_explicit_trusted_scope" \
    untrusted-reuse "untrusted and reuse-disabled scopes must replay cold"
negative "$cases::cancelled_queued_request_never_enters_guard_or_model" \
    cancelled-queued-guard "cancelled queued work entered the guard"
negative "$cases::cancelled_or_failed_steps_cannot_publish_a_candidate_prefix" \
    cancelled-model-step "cancelled or failed step committed model work"
negative "$cases::streaming_disconnect_reaches_the_parked_prefill_and_retires_accounting" \
    disconnect-cancel "disconnect watcher left cancel clear"
negative "$cases::streaming_disconnect_reaches_the_parked_prefill_and_retires_accounting" \
    omit-served "retired stream did not increment served"
negative "$cases::cancel_at_final_guard_after_model_completion_keeps_previous_snapshot" \
    publish-early "candidate published before final guard completed"
negative "$cases::guarded_pool_pressure_retires_without_model_work_and_replays_cold" \
    omit-pool-release "pool refusal omitted the release operation"

stopped="$cases::terminal::stopped_worker_and_panicking_owner_retire_channel_priority_and_parked_calls"
negative "$stopped" worker-retry "owner failure was routed to retry: CPU projection worker stopped"
negative "$stopped" panic-retry "owner failure was routed to retry: scripted owner panic"
negative "$stopped" skip-locked-refusal "prepared contender missed the locked terminal refusal"
negative "$stopped" omit-contender-ack "released contender omitted its acknowledgement"

negative "$supervisor" omit-child-cleanup "child_startup_guard_loss left its fixture behind"
negative "$supervisor" late-probe 'left: Err("late probe entry")' child_startup_guard_loss
negative "$supervisor" omit-guard-completion \
    'left: Err("probe completion acknowledgement missing")' child_startup_guard_loss
negative "$supervisor" omit-retirement 'left: Err("retirement acknowledgement missing")' child_startup_guard_loss
negative "$supervisor" early-stream-ack \
    "reservation and allocation must not acknowledge stream enqueue" child_stream_guard_loss
negative "$supervisor" omit-stream-ack \
    "committed stream send omitted its acknowledgement" child_stream_guard_loss
negative "$supervisor" skip-locked-refusal \
    "prepared contender missed the locked terminal refusal" child_stream_guard_loss
negative "$supervisor" omit-contender-ack \
    "released contender omitted its acknowledgement" child_stream_guard_loss
negative "$supervisor" ack-refused-contender \
    "refused contender was acknowledged as sent" child_stream_guard_loss
negative "$supervisor" drop-after-loss "typed loss dropped the actual runtime" child_typed_model_loss
printf 'lifecycle paired controls complete\n'
