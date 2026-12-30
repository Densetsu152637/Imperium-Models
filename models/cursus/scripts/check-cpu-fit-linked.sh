#!/usr/bin/env bash
set -euo pipefail
umask 077

# The hosted image supplies this ambient root. Keep it out of the whole witness.
unset VCPKG_INSTALLATION_ROOT

scratch="$(mktemp -d)"
cleanup() {
    rm -rf -- "$scratch"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

guard="scripts/check-cpu-fit-linked.py"
# Bind the same immutable arguments to preflight, Cargo and the linked receipt.
readonly -a witness_cargo_args=(
    --config 'profile.test.package.cursus-train.strip="debuginfo"'
    --config 'profile.test.package.cursus-train.debug=0'
    --config 'profile.test.package.sha2.opt-level=3'
    test --offline --locked -p cursus-train --lib --features cuda --no-run --message-format=json
)
/usr/bin/python3 -I -B -S "$guard" preflight "$scratch" "${witness_cargo_args[@]}"
grep -Fxq 'CUDARC_CUDA_VERSION = "13040"' .cargo/config.toml
git diff --quiet HEAD -- Cargo.lock Cargo.toml rust-toolchain.toml .cargo/config.toml crates/cursus-model/Cargo.toml \
    crates/cursus-guard/Cargo.toml crates/cursus-train/Cargo.toml

feature_tree() {
    command cargo tree --offline --locked -p cursus-train --features cuda -e features -i cudarc@0.19.10
}
if ! feature_tree >"$scratch/features" 2>"$scratch/feature-error"; then
    cat "$scratch/feature-error" >&2
    # Only locked dependency absence may invoke the existing Train cache preparation.
    grep -Eq 'attempting to make an HTTP request, but --offline was specified|no matching package named' \
        "$scratch/feature-error"
    printf '%s\n' 'CPU-linked offline feature metadata unavailable; running the approved Train type check'
    command cargo check --locked --all-targets --features cuda -p cursus-train
    feature_tree >"$scratch/features"
fi
cat "$scratch/features"
grep -Fq 'cudarc feature "fallback-dynamic-loading"' "$scratch/features"
if grep -Eq 'cudarc feature "(static-linking|dynamic-linking|nccl-version-from-build-system|cudnn-version-from-build-system|cutensor-version-from-build-system)"' "$scratch/features"; then
    printf '%s\n' 'CPU-linked feature closure contains native linking or an auxiliary toolkit probe' >&2
    exit 1
fi

# This is the only linking command for the witness. No test execution through Cargo.
if ! command cargo "${witness_cargo_args[@]}" >"$scratch/link"; then
    printf '%s\n' 'CPU-linked witness blocked: locked test build failed' >&2
    exit 1
fi
cat >"$scratch/selectors" <<'CASES'
device::tests::cpu_only::cpu_fit_starts_updates_and_resumes_only_the_latest_settled_run
device::tests::cpu_only::cpu_fit_requires_checked_positions_for_start_and_resume
device::tests::cpu_only::cpu_fit_refuses_packed_and_masked_positions_before_start_and_resume
device::tests::cpu_only::cpu_fit_refuses_a_pinned_partial_token_object
device::tests::cpu_only::cpu_fit_layout_proof_checks_exact_pins_and_ordered_inventory
device::tests::cpu_only::cpu_fit_refuses_wrong_profile_scope_and_replayed_authority
device::tests::cpu_only::cpu_fit_refuses_expired_or_mistargeted_one_use_permits
device::tests::cpu_only::cpu_fit_requires_host_exclusivity_reserves_and_fresh_monitoring
device::tests::cpu_only::cpu_fit_withdrawal_stops_the_next_protected_effect
device::tests::cpu_only::cpu_fit_refuses_a_locally_valid_old_or_altered_history_before_restore
device::tests::cpu_only::cpu_fit_holds_unconfirmed_settlement_across_reconnect
device::tests::cpu_only::cpu_fit_does_not_release_staging_across_sessions
device::tests::cpu_only::cpu_fit_preserves_unresolved_intent_when_terminal_metering_fails
device::tests::cpu_only::cpu_fit_refuses_a_new_input_grant_for_an_existing_history
device::tests::cpu_only::cpu_fit_has_no_accelerator_effects
device::tests::cpu_only::r2::cpu_fit_live_and_terminal_peaks_respect_pressure_and_reserves
device::tests::cpu_only::r2::cpu_fit_checkpoints_after_settled_step_peaks
device::tests::cpu_only::r2::cpu_fit_steps_after_settled_staging_peaks
device::tests::cpu_only::r2::cpu_fit_refuses_lower_capacity_before_step_publication
device::tests::cpu_only::r2::cpu_fit_precharges_incremental_dense_work_above_the_observed_floor
device::tests::cpu_only::r2::cpu_fit_reconciles_lost_replies_without_duplicate_debits
device::tests::cpu_only::r2::cpu_fit_restricted_staging_cannot_be_transferred_to_v1
device::tests::cpu_only::r2::cpu_fit_rereads_the_exact_frame_after_reconciliation_before_allocation
device::tests::cpu_only::r2::cpu_fit_final_issuer_decision_observes_withdrawal_during_the_input_callback
CASES
/usr/bin/python3 -I -B -S "$guard" "$scratch/link" "$scratch" "$scratch/selectors" "${witness_cargo_args[@]}"
