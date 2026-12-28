# Princeps native draft replay

`cursus_model::draft` exposes a small recurrent head for the Cursus research decoder.
It projects the committed normalized hidden row into a draft state. Each additional
proposal uses the preceding draft ID and the same recurrent transition. Selection uses
the verifier's legal mask for the current absolute position. Every emitted ID,
correction, bonus and EOS goes through the original target slot. The verifier evaluates
each proposal on its own causal prefix and discards the remaining proposal IDs at the
first rejection.

## Switches

- Start with `Inference::Serial` for the reference path. Build `Inference::Greedy` with a
  `Drafting` value to opt in for one request. Set the maximum horizon and consecutive
  zero-acceptance limit. When that limit is reached, the request continues serially.
  A nonfinite or incompatible head falls back for the affected attempt. In sampled
  requests, the original unit-temperature categorical target owns every draw, including
  the request-local counter.
- Set `Auxiliary::Enabled` independently to add the weighted mean future-ID loss to a
  scalar base loss. Pass the normalized decoder rows and aligned input IDs. A row at
  position `i` starts by predicting the ID at `i + 1`. Mark legal context rows with
  `context_allowed`, eligible labels with `eligible`, and the first row of every document
  with `document_starts`. Supply document-isolated hidden rows for packed input. The
  rollout stops at the first masked label or document boundary, and can use an eligible
  label as input only after scoring it. `Auxiliary::Disabled` returns the base loss
  directly, with or without a head. If all candidate labels are excluded, the base loss
  is also returned directly.
- Use a Burn autodiff device for the objective and update `DraftHead` through its
  `Module` parameters. Use `save_weights` and `restore_weights` to carry the versioned
  head tensors independently of the original target checkpoint.

## Hosted replay and measurements

From `models/cursus`, the standard `cursus-model` tests include the matched CPU replay
and the training, distribution and rollback controls. The focused hosted selector is
`cargo test --locked -p cursus-model draft::tests`.

Run the receipt driver on an authorized CPU runner with:

```sh
cargo test --locked -p cursus-model draft::tests::replay::report_cpu_matrix -- --exact --ignored --nocapture
```

These commands await hosted verification. The driver writes `cursus-draft-replay/1`
JSON records to standard output within the test harness output. A complete measurement
includes the target configuration, layer policy, parameter inventory checksum and scalar
count, tokenizer byte table, workload, sampler, and head state. Each pair uses the same
borrowed target object and checks the exact parameter inventory. The checksum is a
receipt label for the synthetic run. It does not replace the pairing check. Pairing
covers the head-absent serial reference, head-present serial control, enabled greedy
draft, and sampled serial fallback. Separate fixtures exercise free code, constrained
code, prose, structured output, and multilingual bytes. The constrained fixtures supply
a fixed legal set for each position.

The receipt records all prefill and decode requests, including controlled failures and
a cancelled branch with performed target work. The
target counters distinguish invoked calls from calls returning a work trace. Completed
work includes feedback's provisional block applications, halting gate calls and extra
depth-mix projection rows as applicable. An internally failing target call contributes
its invocation and elapsed call time. Its incomplete block work is unknown. A failed
or cancelled branch contributes the work it already performed, with zero newly
committed IDs. Compare proposed, examined, accepted, corrective, bonus and committed
counts separately. The continuation check stages and cancels an additional target
operation after measurement.

The driver records elapsed time where the calls occur. Prefill, head, verification,
target-call and total intervals overlap and should not be added together. The verifier
still executes the target once for each committed ID in each successful fixture.
Synthetic measurements establish correctness and observed work on the fixture shape.
Use the same identity, output, distribution and failed-attempt checks at the intended
deployment shape before enabling a deployment experiment or making a performance
claim. The replay does not measure real workload frequency.
