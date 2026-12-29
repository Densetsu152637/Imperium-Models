#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

printf '%s\n' '+ cargo check --locked --all-targets --features cuda -p cursus-train'
cargo check --locked --all-targets --features cuda -p cursus-train
printf '%s\n' 'CUDA_TYPECHECK_OK: cursus-train'

printf '%s\n' '+ cargo check --locked --all-targets --features cuda -p cursus-server'
cargo check --locked --all-targets --features cuda -p cursus-server
printf '%s\n' 'CUDA_TYPECHECK_OK: cursus-server'
