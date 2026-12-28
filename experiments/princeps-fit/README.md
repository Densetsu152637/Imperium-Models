# Princeps fit admission

The trainer uses a conservative F32 envelope before opening a checkpoint, staging input or constructing a device. The envelope covers persistent state, simultaneous gradients and optimizer workspaces, activations, evaluation, mutable and committed frames, and the bounded operation journal. The independently verified workload adds pressure from overlapping workers and transfers, pinned buffers, fragmentation, cache churn and interrupted writes. VRAM, RAM and storage must each have room for the whole applicable peak and their independent reserves. Missing facts refuse admission.

Dense training, dense probes, sparse probes, deployment probes and native replay require distinct fit permissions. Ordered probes record a separate warm-up and measured phase. A stop closes the series. A further attempt requires fresh authority, and an unchanged failed configuration is withheld. A device error requires recovery before another probe. Concurrent sparse lanes charge the union of active experts. Deployment has a separate **16,000,000,000-byte** simultaneous device ceiling, including prompt and answer cache, internal state, active experts, workspaces and reserve. Only cold experts can be outside the card; host compute for active experts or migration of required state stops the probe.

The trainer does not subtract estimated savings. Any proposed lower bound needs a matched control, numerical parity or a declared quality bound, measured device and host peaks, elapsed work and recovery evidence. Optimizer scratch remains fully charged. A per-tensor scratch estimate would require lifetime and synchronization evidence and a checked end-to-end peak before it could change admission. For the 32,000-token
shared F32 control at batch 1 and length 512, the existing envelope is 22,864,664,672
device bytes. A hypothetical bound of 40 scratch bytes per value of the largest tensor,
with no overlapping scratch and unchanged reload envelope, gives 13,917,827,168 bytes.
The trainer still charges the first figure. F32 length 4,096 projects 56,820,967,424 bytes
before any independent reserve or pressure. Its fixture is a refusal comparison.

## Reference and journal

The independent reference is versioned before the run manifest. It binds the protocol and driver, artifact and control identities, precise model and workload geometry, schedule, tolerances, work revision, seeds, case and input/receipt digests. The manifest pins these reference bytes. Each live fit receipt separately binds the current grant set, selected operation, device, memory policy, lease window and a fresh invocation. Receipt reuse for another invocation or operation fails. Start and resume authenticate before reading a frame or accessing input and recheck the lease, telemetry and grants through live operations.

Every operation may rewrite the journal up to three times. Admission budgets the full scheduled history including starts, resume, staging, evaluation, capture, export and failed optimizer attempts. Space includes the prepared row, intent and footer. The existing journal format, checkpoint cadence and recovery rules remain in force. An incomplete publication or unknown terminal costs still require independent reconciliation.

## Signed evidence receiver

Build a reviewed deployment with the operator's Ed25519 public verification anchor in
`CURSUS_FIT_VERIFIER_ED25519`. This is a 32-byte hexadecimal public key fixed at build time.
A normal build without an anchor refuses configuration. Keep the private key in the
independent approval system. Neither a run, a caller nor a fit transport can set the anchor.
Use `VerifiedFit::connect` with the operator-assigned selector and an implementation of
`FitTransport`, then pass the returned opaque verifier to the trainer or probe entry point.

A transport exchanges at most 256 KiB of UTF-8 JSON in either direction and returns the exact
reply body and its detached signature. Bind each reply to the random challenge and SHA-256 of
the complete request. The request carries version 1, selector, process ID, operation, challenge
and the operation payload. The signed response carries version 1, challenge, request SHA-256,
issuance time in Unix seconds and the typed response payload. Sign the response's original
bytes with the domain prefix `CURSUS-FIT-REPLY-V1` followed by a NUL byte. The key check uses
ring's Ed25519 verifier. A stale, substituted or unsigned response refuses the transition.

The operator must authenticate the actual process and loaded executable/driver identities, own
the approved reference and pin inventory, and verify live authorization independently of
presented digests. Before consuming a receipt, the operator checks this exact grant set,
device and window, canonical checkpoint identity, scoped work, memory policy and reservation.
It must serialize consumption, track unfinished work across process failure and reconcile
the exact charge/lease before any fresh start. Survey replies report current reserve,
pressure, observed peaks, required-state spill, clock offsets, cancellation, withdrawal and the
status of the verified exclusive
lease. Use fresh surveys at every boundary. An optimizer update additionally needs permission
for that step. Probe and completion replies identify the challenged phase and actual supervised
operation. Each probe request carries a shrinking phase budget and absolute permit expiry.
The series is pinned to the run, arm, backend and device. The trainer retains the first
transmitted phase limit and debits elapsed time from that shared allowance. A receipt exceeding
the actual wire limit stops the series. Supply an explicit stop value in each phase reply,
using null for successful work. A poisoned CUDA process must be replaced after independent recovery and verification
of a new lease. A disconnected supervisor leaves its issued work unresolved for reconciliation.

The crate supplies the receiver and wire checks. No real operator, trust anchor, grant, probe
or hardware telemetry is configured by the fixtures. The synthetic signer is available only
inside unit tests.

## Replay

[cases-v1.json](cases-v1.json) lists the expected CPU fixture verdicts. The workspace tests exercise fit arithmetic, launch, resume and ordered probes with fictional authority and fault observations. Hosted checks run the exact `dense_reference_substitution` filter with success output. It prints JSON records with synthetic inputs, raw reference bytes, actual verdicts, refusal receipts and effect counts for launch, resume and increase. Malformed reference inventories are refused before warm-up, while well-formed substitutions isolate the increase boundary. These fixtures provide no measurements of an actual accelerator, training shape or hardware reserve.
