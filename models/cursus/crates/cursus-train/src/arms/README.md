# Cursus pilot mechanism adapters

The strict dense run manifest admits its original three controls. Add a separate
version 1 arm sidecar to opt into adaptive halting, delayed feedback, one
correction, or depth mixing. The sidecar carries the SHA-256 of the exact dense
manifest bytes, four switches, the full control list for each enabled switch,
and optional reasons for disabled arms. Absent switches default to false.
Select a single mechanism and treatment for each comparison. A change to the
sidecar requires fresh state.

The arm forward accepts validated lanes, including segment boundaries and
right-padded lengths. Halting and feedback release each descriptive token trace
after extracting differentiable logits and compact work records. The planner
bounds the current source history separately from the K/V operands held for
backward across a microbatch. It reserves room for K/V adjoints and temporary
packing, and retains one bounded exit label per
microbatch. Position q predicts q+1 only when that target is
observed inside the same segment. Feedback and halting use token-ordered
execution and depth mixing uses an independent parallel forward per segment.
Use the matching model reference to decode and to capture or restore a
request-local branch. A complete snapshot keeps cached rows and any feedback
summary. Restoring a different request or an earlier reset epoch fails.

Adaptive replay uses the policy from the detached probe objective. The objective
fits signed gain, repair or damage events, and paired later probability.
The synthetic fit rejects segment-content overlap between training and
development even when lanes or masks are rearranged. It also rejects a reused
eligible causal prefix through the labelled suffix even if later masked tokens
differ. Pin the frozen policy
digest in the sidecar before using it. The policy binds the fit scope with
its own pin omitted, so fitting and pinning cannot create a hash cycle. Only the
selected dense path contributes the language-model gradient. The hard decision
and its fallback remain outside autodiff.

Feedback uses named compression and expansion matrices. Mix uses one learned
scale on the adjacent-input gate. Active side parameters share the dense
bias-corrected Adam update, with per-name moment counters. Controls that exclude
a parameter's gradient preserve its existing counters.

The synthetic CPU runner exercises forward, accumulation, Adam, exact checkpoint
resume and arm export through bounded in-memory fixtures. Its checkpoint contains
the global update counter, a shared conditional side Adam update count,
exact f32 bits, per-name moments, seeds, switches and selector identity. The
versioned arm export extends the dense loop descriptor and restores the
corresponding reference model for decode. Evaluate the live trained tensors
with `SyntheticArm::with_inference` when comparing them with a CPU export.
It uses the same inference backend as `LoadedArm`. On Flex, plain and
autodiff softmax can round differently. Gradient and training checks keep
the autodiff context. The JSON readers preserve the exact f64
coefficients in fitted policies across checkpoint and export round trips.

To run a selected CPU session, supply the original checked plan, exact input
preregistration and positions, exact version 1 arm manifest and serialized
`ArmSpec` through `SelectedInputs`. Obtain the independently selected verifier
with `VerifiedFit::connect_selected` and pass it to
`Trainer::start_selected_cpu` or `Trainer::resume_selected_cpu`. The
preregistration uses `princeps-pilot-input-preregistration/1`. It links the
checked input, grant IDs and exact `princeps-pilot-positions/1` bytes to the
original run. The independent verifier pins both the selected inputs and a
separate strict FIT reference set. The signed `configure_selected` reply
supplies the regular fit configuration under `fit` and a separate `approval`.
The approval carries the version 1 selection, the hash of the sorted exact
grant digests and the hash of the serialized references. For selected cases,
the work revision is `cursus-selected-arm-macs-v1`. The case arm pin hashes
the compact serialized pair of the dense arm and the selection digest. The
selection digest hashes its typed, serialized record. The independent
`restore` reply acknowledges the committed frame digest, selection, spent
cost, step and new invocation binding before device construction.

The metered trainer stages and verifies objects by digest, samples the checked
ranges, and uses their exact boundaries and observed masks for the chosen
forward and shared Adam update. Its selected checkpoint binds the selector,
source layout, controls and policy to the dense and arm parameters, conditional
Adam times, sampling cursor and random stream. A new permit and separately
signed frame receipt are required on resume. The run must stage its inputs
again. A published update and its charge survive late settlement. Evaluation
needs an independent development grant and approved schedule capacity, and
uses the matching native arm. Exports publish the committed tagged weights to
a new destination under the approved schedule. `SelectedAttemptLog::read`
checks the selected identities, current grants and committed frame before
returning durable evidence, including after a stop.

Work receipts separate actual loop applications, gate and skipped work, feedback
projections and mixing work. Shape-derived optimizer, accumulation, workspace
and evaluation payload estimates are separate from hardware measurements.

An initialized comparison receipt binds the actual segmented examples, starting
weights, selector and treatment to the forward result. The matched adaptive
control executes the same frozen scorer at its prescribed fixed depth and
discards the decision. The ordinary fixed shared-middle control does not run
the scorer. An exact work match is required for the matched control and
unmatchable schedules are refused. Discarded branches contribute forward
work without being charged as retained backward paths.
