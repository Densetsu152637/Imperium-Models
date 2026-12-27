# GPU safeguards

`cursus-server` and `cursus-bench` share the graphics card with the desktop and with other programs. Sustained CUDA load on raised clocks has reset the driver and frozen the computer, where the same load at stock clocks ran clean. The crate `cursus-guard` holds the checks against that; all of them apply to CUDA devices only.

## Before the start

The clocks and the free memory are read through NVIDIA's management library (NVML), which puts no work on the card. Only the card that CUDA uses (device 0) is judged; it is found by its PCI address, because the two libraries number cards differently. The clocks are read at every start and never kept, since a tuning tool can change them at any time.

| Flag | `cursus-server` | `cursus-bench` | Meaning |
|---|---|---|---|
| `--max-core-offset MHZ` | no ceiling | 150 | Do not start with the core clock further above stock |
| `--max-memory-offset MHZ` | no ceiling | 0 | Do not start with the memory clock further above stock |
| `--allow-raised-clocks` | off | off | Start all the same; for a person who takes the risk, not for scripts |
| `--vram-reserve MIB` | 1024 | 1024 | Free memory left to other programs |

`cursus-server` runs short requests with pauses, so it only warns of raised clocks until a ceiling is set. `cursus-bench` (the decode benchmark and `train-step`) loads the card fully for long, the case that reset the driver, and refuses by default. The core default of 150 MHz is a judgement that leaves room for cards sold with raised clocks; it is not a measurement. A refusal prints the flags and values that would allow exactly the clocks it found. Emperor's training has the same check, set in its config.

A clock's raise is the larger of two figures: the offset the driver reports, and how far the highest clock of the top performance state (P0) lies above the highest clock the card supports at stock. The second is needed because an offset set by a tuning tool can leave the driver's own offset at 0. A clock or a card that cannot be read is a warning, not a refusal.

The memory cap is the free memory at the start less the reserve. `cursus-server` refuses models whose weights and caches do not fit in it; `--vram-budget` remains a separate limit on those, not on the pool. CubeCL has no cap of its own, so the pool is compared with the cap between requests (or training steps): growth inside one request shows only afterwards. A server whose pool is over the cap first drops its kept prompt states and gives unused memory back. If that is not enough, the new request fails; a request made after the pool has shrunk is served.

## While running

- **Lost device.** Every device sync is checked. After a failed one (or a panic that names a poisoned device) nothing touches the card again: running and later requests, and `/health`, answer 503 with `"reason": "device_lost"` in the error object. The server ends 5 seconds later with exit code 88. A supervisor must not start it again by itself; restart the computer first. `cursus-bench` ends with the same code.
- **NaN logits.** Greedy picks and the device sampler always return a valid token id, because the embedding lookup that follows is unchecked. A NaN they meet is noted, and the request fails with an error instead of streaming meaningless tokens. The note is read before the first token and every 64 tokens after it. With several slots the requests decode in one batch and share the note: one NaN fails every request on a slot at that moment, and their first tokens may already be out. With the fused kernels switched off on CUDA, greedy picks on the device are not noted.
- **Training steps.** `cursus-bench train-step` runs under `cursus_guard::training::Guard`: the loss must be finite, quantiser codes must lie in their codebook, steps must not exceed ten times their median (at least 2 seconds), and the pool must stay under its cap (at most 11 GiB unless `CURSUS_VRAM_CAP_GB` says otherwise). Its environment variables are described in the module. A step stuck in a device call ends the process with code 86, a run past its timeout with 87.

## Tests

All rules are tested on the CPU with a scripted device and a scripted card (`server/tests/device_guard.rs`, the unit tests of `cursus-guard`), the exit code with a server process whose scripted device is lost. The kernels' own tests need a CUDA card and do not run in CI: `argmax_reports_nan_and_stays_in_range`, `sampler_degenerate_rows_stay_in_range` and `level_tail_clamps_stray_codes` in `kernels_f32` and `kernels_bf16` of `cursus-model`.
