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
corresponding reference model for decode. Production stage, sample, fit,
journal and publication require the existing metered trainer integration and
independent authority.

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
