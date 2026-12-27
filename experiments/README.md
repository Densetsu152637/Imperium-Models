# Experiments

Experimental, non-production code: evaluation pilots and task-set generators for measuring
models. Nothing under `models/` imports it, CI does not build or release it (the one exception: it runs
the synthetic `models-eot`, `princeps-text` and `princeps-pair` tests, the `princeps-pack` claim check, the `princeps-copy-trace` fixtures, the `princeps-context` cases and the `princeps-evidence` tests), and it ships in no package. Each directory is a self-contained research artefact with its own README.

Because it is experimental, it is exempt from the size and documentation limits that apply to the
production code under `models/` (for example the long per-family generator modules in
`guided-harness-pilot/r1/`). If any of it is ever imported by production code, or promoted to a
supported tool, it is held to the full coding rules from that change on.

| Directory | Contents |
|---|---|
| [`guided-harness-pilot`](guided-harness-pilot) | Pilot measuring a small model with and without Imperium's agent loop |
| [`h1c-delegation`](h1c-delegation) | A deterministic multi-step delegation task set |
| [`models-eot`](models-eot) | Retired FisherGate end-of-thought experiment; CI runs its synthetic tests |
| [`princeps-context`](princeps-context) | Length-stratified long-context cases, pinned floors and gates, on synthetic data only |
| [`princeps-text`](princeps-text) | Lossless tokeniser comparison harness on frozen source bytes; CI runs its synthetic tests |
| [`princeps-copy-trace`](princeps-copy-trace) | CPU fixtures grading literal copies and claimed origins in committed outputs; CI runs them |
| [`princeps-evidence`](princeps-evidence) | Sealed cases, exclusion manifest and trajectory scorer for Princeps, on synthetic data only |
| [`princeps-pair`](princeps-pair) | Signed-pair and order diagnostics on completed 32-ID spans; CI runs its CPU fixtures |
| [`princeps-pack`](princeps-pack) | Index of an archived score-packing result; CI checks how its numbers are presented |
