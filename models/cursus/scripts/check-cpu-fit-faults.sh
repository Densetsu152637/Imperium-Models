#!/usr/bin/env bash
set -euo pipefail
umask 077

part="$1"
case "$part" in
    faults) expected_mutations=25; expected_cases=7 ;;
    commit) expected_mutations=11; expected_cases=8 ;;
    history) expected_mutations=10; expected_cases=6 ;;
    peaks) expected_mutations=5; expected_cases=2 ;;
    *) printf 'Unknown CPU FIT control group: %s\n' "$part" >&2; exit 1 ;;
esac
if [[ -v CURSUS_CPU_FIT_CONTROL || -v CURSUS_FIT_VERIFIER_ED25519 ]]; then
    printf 'Hosted CPU FIT controls require an unset fault selector and deployment anchor.\n' >&2
    exit 1
fi

scratch="$(mktemp -d)"
receiver="crates/cursus-train/src/device/receiver.rs"
backup="$scratch/receiver.original.rs"
restore_receiver() {
    if [[ -f "$backup" ]]; then
        cp -- "$backup" "$receiver"
        cmp -s -- "$backup" "$receiver"
    fi
}
cleanup() {
    restore_receiver
    rm -f -- "$backup" "$scratch/test.log"
    rmdir -- "$scratch"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

build_binary() {
    local target="$1" output
    shift
    if ! output="$(cargo test --locked -p cursus-train "$@" --no-run --message-format=json)"; then
        printf '%s\n' "$output" >&2
        return 1
    fi
    python3 -c '
import json, pathlib, sys
matches = set()
for line in sys.stdin:
    record = json.loads(line)
    if (record.get("reason") == "compiler-artifact"
            and record["target"]["name"] == sys.argv[1]
            and record["profile"]["test"] and record.get("executable")):
        matches.add(pathlib.Path(record["executable"]).resolve(strict=True))
if len(matches) != 1:
    raise SystemExit("expected one exact compiled test binary")
binary, = matches
if not binary.is_file():
    raise SystemExit("compiled test artifact is not a file")
print(binary)
' "$target" <<<"$output"
}

require_failure() {
    local selector="$1" path="$2" line="$3" detail="$4" status
    shift 4
    if "$@" >"$scratch/test.log" 2>&1; then
        cat "$scratch/test.log"
        printf 'CPU FIT mutant unexpectedly passed: %s\n' "$selector" >&2
        exit 1
    else
        status=$?
    fi
    cat "$scratch/test.log"
    [[ "$status" == 101 ]]
    grep -Fxq "test $selector ... FAILED" "$scratch/test.log"
    grep -Fq 'test result: FAILED. 0 passed; 1 failed;' "$scratch/test.log"
    awk -v site="$path:$line:" -v detail="$detail" '
        BEGIN { count = detail == "" ? 0 : split(detail, expected, /[|]/) }
        /panicked at / {
            at_site = index($0, site) > 0
            next_line = 1
            if (at_site && count == 0) found = 1
            next
        }
        at_site && count {
            if ($0 == expected[next_line]) {
                next_line++
                if (next_line > count) found = 1
            } else {
                next_line = ($0 == expected[1]) ? 2 : 1
            }
        }
        END { exit !found }
    ' "$scratch/test.log"
}

check_anchor() {
    local selector=cpu_only_production_receiver_requires_anchor_before_transport
    local integration="crates/cursus-train/tests/production_grants.rs"
    local line binary
    cp -- "$receiver" "$backup"
    line="$(python3 - "$receiver" "$integration" <<'PY'
from pathlib import Path
import sys

receiver, integration = (Path(name) for name in sys.argv[1:])
test = integration.read_text()
case = "fn cpu_only_production_receiver_requires_anchor_before_transport() {"
if test.count(case) != 1:
    raise SystemExit("expected a unique inert downstream test")
scope = test.index(case)
check = "assert_eq!(transport.0.load(Ordering::Relaxed), 0);"
located = test.index(check, scope)
if located >= test.index("\nstruct Live", scope):
    raise SystemExit("expected exact inert receiver counter")

data = receiver.read_bytes()
original = b"        connect_cpu_only_pinned(selector, transport, deployment_anchor()?)"
changed = b"""        let anchor = deployment_anchor().inspect_err(|error| {
            if selector.as_bytes() == [b'a'; 64]
                && matches!(error, Error::Admission("independent fit verification key is unconfigured"))
            {
                let _observed = transport.exchange(b"fictional absent-anchor control");
            }
        })?;
        connect_cpu_only_pinned(selector, transport, anchor)"""
if data.count(original) != 1:
    raise SystemExit("expected exactly one absent-anchor receiver boundary")
receiver.write_bytes(data.replace(original, changed, 1))
print(test.count("\n", 0, located) + 1)
PY
)"
    binary="$(build_binary production_grants --test production_grants)"
    require_failure "$selector" 'tests/production_grants.rs' "$line" '  left: 1| right: 0' \
        "$binary" "$selector" --exact --test-threads=1 --show-output
    restore_receiver
    rm -- "$backup"
    binary="$(build_binary production_grants --test production_grants)"
    if ! "$binary" "$selector" --exact --test-threads=1 --show-output >"$scratch/test.log" 2>&1; then
        cat "$scratch/test.log"
        exit 1
    fi
    cat "$scratch/test.log"
    grep -Fxq "test $selector ... ok" "$scratch/test.log"
    grep -Fq 'test result: ok. 1 passed; 0 failed;' "$scratch/test.log"
    printf 'CPU FIT restored downstream anchor check\n'
}

unit="$(build_binary cursus_train --lib)"
unit_digest="$(sha256sum -- "$unit")"
printf 'CPU FIT unit binary sha256: %s\n' "$unit_digest"
declare -A cases=()
mutation_count=0
while IFS=$'\t' read -r group fault suffix source line detail; do
    if [[ "$part" != "$group" ]]; then
        continue
    fi
    selector="device::tests::cpu_only::$suffix"
    cases["$selector"]=1
    ((++mutation_count))
    printf 'CPU FIT mutant %s / %s / %s:%s\n' "$fault" "$selector" "$source" "$line"
    require_failure "$selector" "src/device/tests/$source" "$line" "$detail" \
        env CURSUS_CPU_FIT_CONTROL="$fault" "$unit" "$selector" --exact --test-threads=1 --show-output
done <<'FAULTS'
commit	old-weights	cpu_fit_starts_updates_and_resumes_only_the_latest_settled_run	cpu_only.rs	63
commit	drop-target	cpu_fit_starts_updates_and_resumes_only_the_latest_settled_run	cpu_only.rs	106
faults	missing-layout	cpu_fit_requires_checked_positions_for_start_and_resume	cpu_only.rs	349	CPU FIT requires checked producer positions; resume=false
faults	missing-layout-resume	cpu_fit_requires_checked_positions_for_start_and_resume	cpu_only.rs	349	CPU FIT requires checked producer positions; resume=true
faults	packed-layout	cpu_fit_refuses_packed_and_masked_positions_before_start_and_resume	cpu_only.rs	349	CPU FIT does not support packed documents; resume=false
faults	mask-layout	cpu_fit_refuses_packed_and_masked_positions_before_start_and_resume	cpu_only.rs	349	CPU FIT does not support excluded targets; resume=false
faults	packed-resume	cpu_fit_refuses_packed_and_masked_positions_before_start_and_resume	cpu_only.rs	349	CPU FIT does not support packed documents; resume=true
faults	mask-resume	cpu_fit_refuses_packed_and_masked_positions_before_start_and_resume	cpu_only.rs	349	CPU FIT does not support excluded targets; resume=true
faults	partial-object	cpu_fit_refuses_a_pinned_partial_token_object	cpu_only.rs	349	CPU FIT requires a whole token object per lane; resume=false
faults	preregistration	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	216	changed preregistration bytes must fail the original run pin
faults	position-pin	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	226
faults	byte-bound	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	238	oversized metadata reached the positions pin
faults	host-bound	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	284
faults	inventory	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	276
faults	lane-index	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	269	changed layout field must be refused: shard index
faults	lane-object	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	269	changed layout field must be refused: digest
faults	lane-range	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	269	changed layout field must be refused: range
faults	lane-tokens	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	269	changed layout field must be refused: tokens
faults	mask-length	cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory	cpu_only.rs	269	changed layout field must be refused: shifted length
faults	executable	cpu_fit_refuses_wrong_profile_scope_and_replayed_authority	cpu_only.rs	383	executable_sha256
faults	permit-binding	cpu_fit_refuses_expired_or_mistargeted_one_use_permits	cpu_only.rs	500	mistargeted permit refusal
faults	unclipped-permit	cpu_fit_refuses_expired_or_mistargeted_one_use_permits	cpu_only/issuer.rs	568	assertion `left == right` failed: permit expiry at 1066|  left: 1121| right: 1120
faults	permit-window-end	cpu_fit_refuses_expired_or_mistargeted_one_use_permits	cpu_only.rs	500	over-end permit refusal
faults	include-window-end	cpu_fit_refuses_expired_or_mistargeted_one_use_permits	cpu_only/issuer.rs	571	closed synthetic window at 1120
faults	reuse-issued-window	cpu_fit_refuses_expired_or_mistargeted_one_use_permits	cpu_only/issuer.rs	586	assertion `left == right` failed: fresh generation has a new signed window
faults	zero-storage-reserve	cpu_fit_requires_host_exclusivity_reserves_and_fresh_monitoring	cpu_only.rs	524	accepted zero storage reserve
faults	nonexclusive	cpu_fit_requires_host_exclusivity_reserves_and_fresh_monitoring	cpu_only.rs	552	accepted nonexclusive host
commit	step-publication	cpu_fit_withdrawal_stops_the_next_protected_effect	cpu_only.rs	656	published after explicit withdrawal
commit	history-digest	cpu_fit_refuses_a_locally_valid_old_or_altered_history_before_restore	cpu_only.rs	741	accepted altered settled history
commit	missing-ack	cpu_fit_holds_unconfirmed_settlement_across_reconnect	cpu_only.rs	773	accepted unconfirmed step settlement
commit	cross-session	cpu_fit_does_not_release_staging_across_sessions	cpu_only.rs	822	accepted staging from another CPU session
commit	terminal-known	cpu_fit_preserves_unresolved_intent_when_terminal_metering_fails	cpu_only.rs	857	  left: 2| right: 1
commit	grant-lineage	cpu_fit_refuses_a_new_input_grant_for_an_existing_history	cpu_only.rs	894
history	duplicate-debit	r2::cpu_fit_reconciles_lost_replies_without_duplicate_debits	cpu_only/r2.rs	352	  left: 2| right: 1
history	legacy-staging	r2::cpu_fit_restricted_staging_cannot_be_transferred_to_v1	cpu_only/r2.rs	410	legacy sampler crossed the CPU staging boundary
history	reread	r2::cpu_fit_rereads_the_exact_frame_after_reconciliation_before_allocation	cpu_only/r2.rs	470	restored the replaced frame
commit	survey-sample	r2::cpu_fit_final_issuer_decision_observes_withdrawal_during_the_input_callback	cpu_only/r2.rs	581
commit	survey-update	r2::cpu_fit_final_issuer_decision_observes_withdrawal_during_the_input_callback	cpu_only/r2.rs	584
commit	survey-publish	r2::cpu_fit_final_issuer_decision_observes_withdrawal_during_the_input_callback	cpu_only/r2.rs	578	published after withdrawal in the authority callback
history	ram-reserve	r2::cpu_fit_live_and_terminal_peaks_respect_pressure_and_reserves	cpu_only/r2.rs	80	Live peak at [11965905, 11960000]
history	storage-reserve	r2::cpu_fit_live_and_terminal_peaks_respect_pressure_and_reserves	cpu_only/r2.rs	80	Live peak at [11965904, 11960001]
history	worker-pressure	r2::cpu_fit_live_and_terminal_peaks_respect_pressure_and_reserves	cpu_only/r2.rs	80	Live peak at [11965905, 11960000]
history	keep-ram	r2::cpu_fit_checkpoints_after_settled_step_peaks	cpu_only/r2.rs	104	checkpoint at [11999999, 12000000]: Stop(Resource)
history	keep-storage	r2::cpu_fit_checkpoints_after_settled_step_peaks	cpu_only/r2.rs	104	checkpoint at [12000000, 11999999]: Stop(Resource)
history	keep-ram	r2::cpu_fit_steps_after_settled_staging_peaks	cpu_only/r2.rs	104	step at [11999999, 12000000]: Stop(Resource)
history	keep-storage	r2::cpu_fit_steps_after_settled_staging_peaks	cpu_only/r2.rs	104	step at [12000000, 11999999]: Stop(Resource)
peaks	forget-live-ram	r2::cpu_fit_refuses_lower_capacity_before_step_publication	cpu_only/r2.rs	221	Live at [11999999, 12000000]
peaks	forget-live-storage	r2::cpu_fit_refuses_lower_capacity_before_step_publication	cpu_only/r2.rs	221	Live at [12000000, 11999999]
peaks	forget-terminal-ram	r2::cpu_fit_refuses_lower_capacity_before_step_publication	cpu_only/r2.rs	221	Terminal at [11999999, 12000000]
peaks	forget-terminal-storage	r2::cpu_fit_refuses_lower_capacity_before_step_publication	cpu_only/r2.rs	221	Terminal at [12000000, 11999999]
peaks	work-floor	r2::cpu_fit_precharges_incremental_dense_work_above_the_observed_floor	cpu_only/r2.rs	272
FAULTS

[[ "$mutation_count" == "$expected_mutations" ]]
[[ "${#cases[@]}" == "$expected_cases" ]]
[[ "$(sha256sum -- "$unit")" == "$unit_digest" ]]
if ! "$unit" "${!cases[@]}" --exact --test-threads=1 --show-output >"$scratch/test.log" 2>&1; then
    cat "$scratch/test.log"
    exit 1
fi
cat "$scratch/test.log"
for selector in "${!cases[@]}"; do
    grep -Fxq "test $selector ... ok" "$scratch/test.log"
done
grep -Fq "test result: ok. $expected_cases passed; 0 failed;" "$scratch/test.log"
printf 'CPU FIT restored unit selectors: %s\n' "$expected_cases"

if [[ "$part" == peaks ]]; then
    check_anchor
fi
