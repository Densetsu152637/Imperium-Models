# Cursus model inference

The [`looped::offload`](src/looped/offload.rs) API loads a saved fixed-loop v1 checkpoint for inference at one `Schedule`. It supports three placement policies using the same checkpoint and prompt scoring rules.

| Policy | Tied vocabulary placement and execution |
| --- | --- |
| `VocabularyPlacement::Primary` | One primary table for embedding and scoring |
| `VocabularyPlacement::Split` with `SplitExecution::Serial` | Primary prefix scores first, then the CPU suffix scores |
| `VocabularyPlacement::Split` with `SplitExecution::Concurrent` | The CPU suffix job is submitted before primary projection begins |

The seam is `config.vocab - cpu_suffix`. Each token uses the same shard for its input embedding and output score. Attention, fixed-depth execution, final normalization and KV remain on primary. The result is one finite F32 row in token ID order. Primary precision can be F32 or BF16. In BF16 mode the CPU shard is rounded to BF16 before widening to F32 and uses F32 accumulation.

Pass a stable v1 checkpoint, its expected `LoopConfig`, the intended schedule, a Flex staging device and an already configured inference device for primary. The primary device can use Flex or CUDA when its backend is enabled. Set the primary device's default float dtype to the requested precision before using that device. Set `max_load_host_bytes` to the host payload budget available during placement.

The loader validates the v1 tensor descriptors before materializing F32, F16 or BF16 weights on Flex. The configured depth, split and finite values are checked before primary upload. Placement copies each shard independently, drops the full staging table and verifies the primary prefix backing capacity before upload. `OffloadFootprint` reports the mapped file size, F32 staging payload, conservative host placement peak, steady shard allocation sizes and explicit per-row transfer buffers. Device allocator reservations, attention workspace, KV and caller-retained snapshots add to those figures.

## Request lifecycle

1. Load `OffloadLm` on the primary device owner thread and call `new_state(request, max_positions)`. Model, state and snapshot handles stay on this thread.
2. Call `prefill` for uncached prompt tokens. It advances all rows and reads logits only for the last new token. An empty chunk returns `None`.
3. Feed a generated token back with `step(state, token, true, cancel)` when its next-token scores are needed. Use `false` to advance state without a readout.
4. Use `snapshot` and `restore` within the same request lineage. A consumer that caches logits alongside a snapshot must keep the row from the same completed step. `reset` starts a new lineage and retires its old snapshots.

The scorer borrows committed attention rows and stages only the new token until completion. Supply an `AtomicBool` so the request owner can cancel. The model checks cancellation at safe boundaries, drains the one pending CPU job and completes primary transfers before reuse. A recoverable error leaves the current token uncommitted. Prior successful tokens in a prefill chunk remain committed. On `DeviceLost`, retire the affected device and its requests. The model marks that context terminal, stops and joins its CPU worker, and retains its affected device buffers until process exit. `PrimaryPanicked` and `WorkerStopped` also retire the model instance. With either error, the library stops accepting work and releases buffers normally when they are dropped.

The existing `LoopLm` path remains the ordinary full-scoring control. The three opt-in modes produce operation counters for matched comparisons. Consider latency, allocator usage and device loss behavior unverified on real hardware until measured.
