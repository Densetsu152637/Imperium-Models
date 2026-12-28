# Princeps fit admission

The trainer uses a conservative F32 envelope before opening a checkpoint, staging input or constructing a device. The envelope covers persistent state, simultaneous gradients and optimizer workspaces, activations, evaluation, mutable and committed frames, and the bounded operation journal. The independently verified workload adds pressure from overlapping workers and transfers, pinned buffers, fragmentation, cache churn and interrupted writes. VRAM, RAM and storage must each have room for the whole applicable peak and their independent reserves. Missing facts refuse admission.

Dense training, dense probes, sparse probes, deployment probes and native replay require distinct fit permissions. Ordered probes record a separate warm-up and measured phase. A stop closes the series. A further attempt requires fresh authority, and an unchanged failed configuration is withheld. A device error requires recovery before another probe. Concurrent sparse lanes charge the union of active experts. Deployment has a separate **16,000,000,000-byte** simultaneous device ceiling, including prompt and answer cache, internal state, active experts, workspaces and reserve. Only cold experts can be outside the card; host compute for active experts or migration of required state stops the probe.

The trainer does not subtract estimated savings. Any proposed lower bound needs a matched control, numerical parity or a declared quality bound, measured device and host peaks, elapsed work and recovery evidence. Optimizer scratch remains fully charged. A per-tensor scratch estimate would require lifetime and synchronization evidence and a checked end-to-end peak before it could change admission.

## Reference and journal

The independent reference is versioned before the run manifest. It binds the protocol and driver, artifact and control identities, precise model and workload geometry, schedule, tolerances, work revision, seeds, case and input/receipt digests. The manifest pins these reference bytes. Each live fit receipt separately binds the current grant set, selected operation, device, memory policy, lease window and a fresh invocation. Receipt reuse for another invocation or operation fails. Start and resume authenticate before reading a frame or accessing input and recheck the lease, telemetry and grants through live operations.

Every operation may rewrite the journal up to three times. Admission budgets the full scheduled history including starts, resume, staging, evaluation, capture, export and failed optimizer attempts. Space includes the prepared row, intent and footer. The existing journal format, checkpoint cadence and recovery rules remain in force. An incomplete publication or unknown terminal costs still require independent reconciliation.

## Replay

[cases-v1.json](cases-v1.json) lists the expected CPU fixture verdicts. The workspace tests exercise fit arithmetic, launch, resume and ordered probes with fictional authority and fault observations. Research can replay the versioned reference substitutions using the hosted workspace's `dense_reference_substitution` filter. With output enabled the case prints JSON records identifying accepted and refused launch, resume and increase cases. These fixtures provide no measurements of an actual accelerator, training shape or hardware reserve.
