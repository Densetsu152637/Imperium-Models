# Imperium Models Changelog

### 0.1.1 (unreleased)

#### Added

- MODELS-EOT/2-harness: add a CUDA half-precision option to the end-of-thought experiment's adapter, a three-arm comparison runner with a fixed protocol, repository-authored prompt sets and a port of Imperium's loop rule. No model run has been made.

### 0.1.0 (unreleased)

#### Added

- (#42) Add the NCM runtime and model configurations, including variable-length batching, hybrid memory, fused and graphed decode paths, and 1B configurations.
- (#68) Add issue and pull request templates that describe node and release-train workflow and validation expectations.
- (#69) Reuse aligned concept prefixes and prioritize interactive NCM requests, with cancellation-aware batching and cache-hit comparisons.
- (#70) Add an offline CPU FisherGate edit and paired evaluation harness, with synthetic contract checks. Model reproduction and held-out Qwen3 results were dropped without a run.
- (#71) Add NCM continuation scoring, forced continuations, schema-constrained JSON replies, and required function-call validation.
- (#72) NCM server labels visible regions in inline PNG and JPEG images using connected components or an explicitly configured loopback vision expert, and returns labels as JSON. The `label_image` example writes one HTML report with the source image, overlaid bounds, and feature labels.
- (#73) Add a local loopback diffusion service compatible with Imperium's image-generation endpoint, with offline validation of configured Stable Diffusion and Stable Diffusion XL artifacts.
