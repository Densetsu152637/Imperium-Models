# GPU safeguards

`ncm-server` and `ncm-bench` share the graphics card with the desktop and with other programs. Sustained CUDA load on raised clocks has reset the driver and frozen the computer, where the same load at stock clocks ran clean. The crate `ncm-guard` holds the checks against that; all of them apply to CUDA devices only.

## Before the start

The clocks and the free memory are read through NVIDIA's management library (NVML), which puts no work on the card.

| Flag | Default | Meaning |
|---|---|---|
| `--max-core-offset MHZ` | 0 | Core clock allowed above stock |
| `--max-memory-offset MHZ` | 0 | Memory clock allowed above stock |
| `--allow-raised-clocks` | off | Start all the same; for a person who takes the risk, not for scripts |
| `--vram-reserve MIB` | 1024 | Free memory left to other programs |

A clock counts as raised by the larger of two figures: the offset the driver reports, and how far the highest clock of the top performance state (P0) lies above the highest clock the card supports at stock. The second is needed because an offset set by a tuning tool can leave the driver's own offset at 0. A card sold with raised clocks may therefore be refused; set the ceiling to what the message names. A clock that cannot be read is a warning, not a refusal.

The memory cap is the free memory at the start less the reserve, and at most `--vram-budget`. `ncm-server` refuses models that do not fit in it. CubeCL has no cap of its own, so the pool is compared with the cap between requests (or training steps): growth inside one request shows only afterwards. A pool over its cap gives unused memory back first; if that is not enough, the request fails and the server serves on.

## While running

- **Lost device.** Every device sync is checked. After a failed one (or a panic that names a poisoned device) nothing touches the card again: running and later requests, and `/health`, answer 503 with `"reason": "device_lost"` in the error object. The server ends 5 seconds later with exit code 88. A supervisor must not start it again by itself; restart the computer first. `ncm-bench` ends with the same code.
- **NaN logits.** Greedy picks and the device sampler always return a valid token id, because the embedding lookup that follows is unchecked. A NaN they meet is noted, and the request fails with an error instead of streaming meaningless tokens. The note is read before the first token and every 64 tokens after it. With the fused kernels switched off on CUDA, greedy picks on the device are not noted.
- **Training steps.** `ncm-bench train-step` runs under `ncm_guard::training::Guard`: the loss must be finite, quantiser codes must lie in their codebook, steps must not exceed ten times their median (at least 2 seconds), and the pool must stay under its cap (11 GiB at most by default). Its environment variables are described in the module. A step stuck in a device call ends the process with code 86, a run past its timeout with 87.

## Tests

All rules are tested on the CPU with a scripted device and a scripted card (`runtime/tests/device_guard.rs`, the unit tests of `ncm-guard`). The kernels' own tests need a CUDA card and do not run in CI: `argmax_reports_nan_and_stays_in_range`, `sampler_degenerate_rows_stay_in_range` and `level_tail_clamps_stray_codes` in `kernels_f32` and `kernels_bf16` of `ncm-model`.
