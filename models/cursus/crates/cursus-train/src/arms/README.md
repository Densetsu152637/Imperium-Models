# Cursus pilot mechanism adapters

The strict dense run manifest admits its original three controls. Add a separate
version 1 arm sidecar to opt into adaptive halting, delayed feedback, one
correction, or depth mixing. The sidecar carries the SHA-256 of the exact dense
manifest bytes, four switches, the full control list for each enabled switch,
and optional reasons for disabled arms. Absent switches default to false.
Select a single mechanism and treatment for each comparison. A change to the
sidecar requires fresh state.

The arm forward accepts validated lanes, including segment boundaries and
right-padded lengths. Position q predicts q+1 only when that target is
observed inside the same segment. Feedback and halting use token-ordered
execution and depth mixing uses an independent parallel forward per segment.
Use the matching model reference to decode and to capture or restore a
request-local branch. A complete snapshot keeps cached rows and any feedback
summary. Restoring a different request or an earlier reset epoch fails.

Adaptive replay uses the policy from the detached probe objective. The objective
fits signed gain, repair or damage events, and paired later probability.
The frozen policy links training and development evidence by digest. Only the
selected dense path contributes the language-model gradient. The hard decision
and its fallback remain outside autodiff.

Feedback uses named compression and expansion matrices. Mix uses one learned
scale on the adjacent-input gate. Active side parameters share the dense
bias-corrected Adam update, with per-name moment counters. Controls that exclude
a parameter's gradient preserve its existing counters.

The synthetic CPU runner exercises forward, accumulation, Adam, exact checkpoint
resume and arm export through bounded in-memory fixtures. Its checkpoint contains
exact f32 bits, per-name moments, seeds, switches and selector identity. The
versioned arm export extends the dense loop descriptor and restores the
corresponding reference model for decode. Production stage, sample, fit,
journal and publication require the existing metered trainer integration and
independent authority.

Work receipts separate actual loop applications, gate and skipped work, feedback
projections and mixing work. Shape-derived optimizer, accumulation, workspace
and evaluation payload estimates are separate from hardware measurements.
