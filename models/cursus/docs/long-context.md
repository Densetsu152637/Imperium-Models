# Native long context

One request must take at least 1,000,000 input tokens plus a separate, nonzero answer allowance, with all state for both on one 16 GB card. `cursus_model::long_context` specifies how that is counted and priced, and tests the behavior a state layout must reproduce. Everything here is accounting and tiny CPU fixtures. No million-token run has been executed, no layout is measured on the card and no model is trained at this length.

## Window accounting

- **Tokenizer.** A contract accepts only the SHA-256 of the 32k byte BPE artifact (`NATIVE_TOKENIZER_SHA256`), the `file_sha256` recorded in [the text harness pin](../../../experiments/princeps-text/pin.json). Every span carries the digest it was counted with, and another digest is refused. The artifact file is not in Git, and accounting trusts the caller's counts.
- **Positions.** RoPE over absolute integers from zero, never wrapped or rescaled within a request. Framing and special tokens take positions. A contract accepts only the native base with no rescaling.
- **Aliasing.** The slowest rotation must not complete a turn within input capacity plus allowance: `2π · scale · base^((head_dim − 2) / head_dim)` positions. With 64 values per head, the decoder's usual base of 10,000 covers 47,117 positions and is refused at this length; a base of 1e7 covers about 38 million. This rule is stricter than exact collision of the whole rotation.
- **Base.** The owner decided on 27 December 2026 to raise the native base from 10,000 to 1e7 (`NATIVE_ROPE_BASE`, `PositionRule::native`). `configs/loop-tiny.toml` and the tiny comparison fixtures keep 10,000: they are test models far below 1,000,000 positions and `NativeSession` checks them against their own length.
- **Coverage.** Spans are contiguous from zero. Only `Native` spans count toward the minimum, and their sum must equal the source's full token count. Retrieval, harness summaries, other calls' output and padding cost state and never count. Gaps, reuse, cuts, a short source and input over capacity are refused.

`Coverage` can only come from `NativeContract::cover`, so the budget cannot be priced for a shortened prompt under the same contract.

## Budget

`Admission::new` prices every request at its full answer length and adds the card's use: driver, reserve, weights, active and staged experts, workspace and staging buffers. Per request and per logical depth it charges keys, values, scales, sparse index, summaries, latents for evicted positions, recurrent state and branch copies, then fed-back state and head scratch. Every branch, with or without private rows, is charged its own recurrent and fed-back state plus its rows and their summaries. Each ledger line is rounded to the layout's alignment; rounding of each stored tensor is not modelled.

- Depths with tied weights are priced separately and share nothing.
- Simultaneous requests are priced separately.
- Capacity is the measured available bytes, never above 16,000,000,000. Without a measurement the result is marked as a projection.
- Only cold experts may be offloaded. A fully resident fit is reported separately.
- A layout in which no depth keeps anything for positions its window evicts is refused.

`StateLayout::dense` derives the first dense pilot's rows from its `LoopConfig`. No pilot shape is frozen. The test shape (12 logical depths, 2 key/value heads of 64 values, 16-bit rows) needs 6.35 GB of keys and values for 1,000,000 input plus 32,768 answer positions. With the test's placeholder card figures, two such requests fit in 15.5 GB and three do not. The card figures are not measurements.

## CPU reference

`NativeSession` feeds the dense decoder chunk by chunk and refuses a chunk that does not start at the next position. The reference is the uncached full-sequence pass. The tests compare every chunk split, window eviction, separate branches and requests, speculative rollback, reset and a restart from saved weights that replays the whole input. A future sparse, compressed or recurrent mechanism needs the same comparisons against its own specified reference; none is implemented here.

## Gates

The [measurement cases](../../../experiments/princeps-context/README.md) hold the pinned floors. Full training needs an actual deployment-shape run, and release also needs trained quality from N-9. Long prompt processing and generation are timed separately.
