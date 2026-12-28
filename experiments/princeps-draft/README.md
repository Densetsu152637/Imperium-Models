# Princeps native draft replay

`cursus_model::draft` exposes a small recurrent head for the Cursus research decoder.
It projects the committed normalized hidden row into a draft state. Each additional
proposal uses the preceding draft ID and the same recurrent transition. Selection uses
the verifier's legal mask for the current absolute position. Every emitted ID,
correction, bonus and EOS goes through the original target slot. The verifier evaluates
each proposal on its own causal prefix and discards the remaining proposal IDs at the
first rejection.

## Inference and training switches

- Start with `Inference::Serial` for the reference path. Build `Inference::Greedy` with a
  fresh `Drafting` value to opt in for one request. Set the maximum horizon and consecutive
  zero-acceptance limit. When that limit is reached, the request continues serially.
  A nonfinite or incompatible head falls back for the affected attempt. In sampled
  requests, the original unit-temperature categorical target owns every draw, including
  the request-local counter.
- Set `Auxiliary::Enabled` independently to add the weighted mean future-ID loss to a
  scalar base loss with the same dtype and device. Pass the normalized decoder rows and
  aligned input IDs. A row at position `i` starts by predicting the ID at `i + 1`. Mark
  legal context rows with `context_allowed`, eligible labels with `eligible`, and the first
  row of every document with `document_starts`. Supply document-isolated hidden rows for
  packed input. The rollout stops at the first masked label or document boundary, and can
  use an eligible label as input only after scoring it. `Auxiliary::Disabled` returns the
  base loss directly, with or without a head. If all candidate labels are excluded, the
  base loss is also returned directly.
- Use a Burn autodiff device for the objective and update `DraftHead` through its
  `Module` parameters. Use `save_weights` and `restore_weights` to carry the versioned
  head tensors independently of the original target checkpoint.

## Paired measurement API

Use `draft::measurement::measure_pair` with one `Case`, a head, the draft `Policy` and a
detokenizer that returns exact continuation bytes. Supply pinned artifact identities for
the model, layers, target parameters, tokenizer, head parameters and workload. The runner
borrows one immutable target and shares the prompt, limits, original sampler and explicit
legal controls across all treatments. The caller vouches for the artifact labels. The
returned `PairMeasurement` binds the actual request settings, proposal policy and as-run
receipts together. Use `binding()`, `head()`, `policy()` and `arms()` for shared read-only
views. Serialized observations may be inspected as data. They convey no authority to
run, publish or attest an experiment.

Call `validate` to require head-absent serial, head-present serial and enabled controls in
each pairing. An enabled greedy arm must verify proposals. An enabled sampled arm must
preserve the serial draws and publish at least one sampled batch to earn paired credit.
A zero-room request still returns its diagnostic records. The reference gate requires exact
IDs, bytes and state,
including a separate serial check at every publication boundary and one cancelled
continuation. `validate_against` additionally checks the intended target and workload
binding. Before crediting the result, compare `policy().horizon` and `policy().reject_after`
separately with the manifest's intended horizon and consecutive zero-acceptance limit.
Withhold credit when a required treatment is missing, the head fails, target work is unknown,
or a comparison does not complete. The returned receipts still carry observed work and actual
outcomes. Use `measure_cancelled_branch` to record standalone staged verification with
rollback evidence or an error. Use its `binding()` and `receipt()` accessors to inspect
the bound diagnostic.

## Hosted fixtures

From `models/cursus`, the standard `cursus-model` tests include the paired CPU replay,
causal and rollback controls, training and sampled distributions. The focused selector is
`cargo test --locked -p cursus-model draft::tests`.

Run the receipt driver on an authorized CPU runner with:

```sh
cargo test --locked -p cursus-model draft::tests::replay::report_cpu_matrix -- --exact --ignored --nocapture
```

These commands await hosted verification. Both invocations build the same
`cursus-draft-replay/2` records. The second also emits JSON lines within the test harness
output. The matrix includes fixed depth, halting, feedback and depth mix, with free code,
constrained code, prose, structured output and multilingual bytes. The constrained fixtures
supply a fixed legal set for each position.

Target counters distinguish attempted calls, calls returning work traces, and calls with
unknown incomplete internal work. Completed work includes block applications, readouts,
halting gates, feedback projections including provisional block work, and depth-mix extra
projection rows and blend/gate operations. Failed and cancelled branches retain performed
work. The transcripts include proposed, examined, accepted, corrective, bonus and
committed counts. Memory traffic and incomplete internal operations remain outside these
counters.

The measured intervals cover prefill and attempted decode, including the score readbacks
those operations need. Case cloning, serial oracle work, cache readbacks for parity,
detokenization and serialization run outside those intervals. Head and target timings are
nested within decode. They should not be added to it. The verifier still executes a target
step for each committed ID. The driver supplies no speed estimate or production frequency.
Repeat the correctness, failure and work controls at the intended deployment shape before
making a deployment or performance claim.
