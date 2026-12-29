#!/usr/bin/env bash
set -euo pipefail
umask 077

if libc_version="$(getconf GNU_LIBC_VERSION 2>/dev/null)" &&
    [[ "$libc_version" =~ ^glibc\ [0-9]+(\.[0-9]+)+$ ]]; then
    printf 'CPU FIT hosted libc %s\n' "$libc_version"
else
    printf 'CPU FIT hosted libc unavailable\n'
fi
for tool in readelf strace ldconfig; do
    if command -v "$tool" >/dev/null 2>&1; then
        present=yes
    else
        present=no
    fi
    printf 'CPU FIT hosted %s present %s\n' "$tool" "$present"
done

pilot_temp="$1"
packed_name="$2"
ordinary_name="princeps-pilot-cpu-fit"
altered_name="princeps-pilot-cpu-fit-altered"
export_test="pilot::tests::export::export_cpu_fit_single_document_bundle"
bridge_test="device::tests::cpu_only::frozen_producer_cpu_fit_transaction"

cleanup_bridge() {
    local name
    for name in "$ordinary_name" "$altered_name"; do
        if [[ -d "$pilot_temp/$name" ]]; then
            rm -f -- "$pilot_temp/$name/bundle.json"
            rmdir -- "$pilot_temp/$name"
        fi
    done
}
trap cleanup_bridge EXIT

if ! exporter="$(TMPDIR="$pilot_temp" CURSUS_PILOT_SYNTHETIC_SCRATCH="$ordinary_name" \
    cargo test --locked -p cursus-sft --lib "$export_test" -- --ignored --exact --show-output 2>&1)"; then
    printf '%s\n' "$exporter" >&2
    exit 1
fi
printf '%s\n' "$exporter"
grep -Fxq "test $export_test ... ok" <<<"$exporter"
grep -Fq 'test result: ok. 1 passed; 0 failed;' <<<"$exporter"
pin_prefix='cpu-fit bridge export sha256='
export_pin="$(sed -n "s/^${pin_prefix}//p" <<<"$exporter")"
[[ "$export_pin" =~ ^[0-9a-f]{64}$ ]]

run_bridge() {
    TMPDIR="$pilot_temp" CURSUS_PILOT_SYNTHETIC_SCRATCH="$packed_name" \
        CURSUS_CPU_FIT_BRIDGE_SCRATCH="$1" CURSUS_CPU_FIT_BRIDGE_SHA256="$export_pin" \
        CURSUS_CPU_FIT_BRIDGE_FAULT="$2" \
        cargo test --locked -p cursus-train --lib "$bridge_test" \
        -- --ignored --exact --test-threads=1 --show-output
}

require_bridge_pass() {
    local bundle="$1" marker="$2" output
    if ! output="$(run_bridge "$bundle" none 2>&1)"; then
        printf '%s\n' "$output" >&2
        exit 1
    fi
    printf '%s\n' "$output"
    grep -Fxq "test $bridge_test ... ok" <<<"$output"
    grep -Fq 'test result: ok. 1 passed; 0 failed;' <<<"$output"
    grep -Fxq 'cpu-fit bridge transaction complete' <<<"$output"
    printf 'cpu-fit bridge pass after %s\n' "$marker"
}

require_bridge_fault() {
    local bundle="$1" fault="$2" marker="$3" output status
    if output="$(run_bridge "$bundle" "$fault" 2>&1)"; then
        printf '%s\n' "$output" >&2
        printf 'cpu-fit bridge fault unexpectedly passed: %s\n' "$marker" >&2
        exit 1
    else
        status=$?
    fi
    printf '%s\n' "$output"
    [[ "$status" == 101 ]]
    grep -Fxq "test $bridge_test ... FAILED" <<<"$output"
    grep -Fq 'test result: FAILED. 0 passed; 1 failed;' <<<"$output"
    grep -Eq "^(assertion .* failed: )?cpu-fit bridge: $marker$" <<<"$output"
    printf 'cpu-fit bridge observed fault: %s\n' "$marker"
    if [[ "$bundle" == "$altered_name" ]]; then
        cp -- "$pilot_temp/$ordinary_name/bundle.json" "$pilot_temp/$bundle/bundle.json"
    fi
    require_bridge_pass "$bundle" "$marker"
}

require_bridge_pass "$ordinary_name" baseline
mkdir -- "$pilot_temp/$altered_name"
cp -- "$pilot_temp/$ordinary_name/bundle.json" "$pilot_temp/$altered_name/bundle.json"
printf ' ' >>"$pilot_temp/$altered_name/bundle.json"
require_bridge_fault "$altered_name" none "artifact digest"
require_bridge_fault "$ordinary_name" source-object "training source object"
require_bridge_fault "$ordinary_name" packed-layout "packed layout refusal"
require_bridge_fault "$ordinary_name" packed-observation "packed effects"
require_bridge_fault "$ordinary_name" development-read "staged training reads"
require_bridge_fault "$ordinary_name" sample "sampled lane lengths"
require_bridge_fault "$ordinary_name" targets "measured targets"
require_bridge_fault "$ordinary_name" padding "measured padding"
require_bridge_fault "$ordinary_name" attention "measured attention"
require_bridge_fault "$ordinary_name" update "effective update"
require_bridge_fault "$ordinary_name" settlement "step settlement"
require_bridge_fault "$ordinary_name" base-dispatch "base-only resume refusal"
require_bridge_fault "$ordinary_name" restore "fresh restore"
