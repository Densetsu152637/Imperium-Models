# Experiments

Experimental, non-production code: evaluation pilots and task-set generators for measuring
models. Nothing under `models/` imports it, CI does not build or release it (the one exception: it runs
the synthetic `models-eot` and `princeps-text` tests and the `princeps-pack` claim check), and it ships in no package. Each directory is a self-contained research artefact with its own README.

Because it is experimental, it is exempt from the size and documentation limits that apply to the
production code under `models/` (for example the long per-family generator modules in
`guided-harness-pilot/r1/`). If any of it is ever imported by production code, or promoted to a
supported tool, it is held to the full coding rules from that change on.

| Directory | Contents |
|---|---|
| [`guided-harness-pilot`](guided-harness-pilot) | Pilot measuring a small model with and without Imperium's agent loop |
| [`h1c-delegation`](h1c-delegation) | A deterministic multi-step delegation task set |
| [`models-eot`](models-eot) | Retired FisherGate end-of-thought experiment; CI runs its synthetic tests |
| [`princeps-text`](princeps-text) | Lossless tokeniser comparison harness on frozen source bytes; CI runs its synthetic tests |
| [`princeps-pack`](princeps-pack) | Index of an archived score-packing result; CI checks how its numbers are presented |
