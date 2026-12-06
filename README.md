# Imperium-Models

Training code, evaluation harnesses and a local inference runtime for the models behind
[Imperium](https://github.com/Densetsu152637/Imperium-AI)'s agent roles.

**Status:** no model has been trained or released yet. The repository holds the code, configs,
tests and data tooling; weights do not exist. When training is done, weights are planned for
Hugging Face under Apache-2.0.

## Direction

- **One model family, Princeps.** A 250M "Princeps-Lite" comes first, and a larger final model
  follows. The Next Concept Modelling (NCM) code in [`models/ncm`](models/ncm) is its home.
- **Emperor and Consul are harness profiles, not separate models.** Emperor is the root profile
  and Consul the critic profile, both running over the one local model. The harnesses live in the
  [Imperium-AI](https://github.com/Densetsu152637/Imperium-AI/tree/experimental/harnesses)
  repository; the evals that score them stay here.
- **The earlier Qwen3.5 LoRA line is retired.** Emperor (4B and 2B) and Consul (4B and 2B) were
  planned as LoRA fine-tunes of Qwen3.5. Their pipelines remain in `models/emperor` and
  `models/consul` as history and for the shared tooling described below.

## Layout

| Path | Contents |
| --- | --- |
| [`models/ncm`](models/ncm) | Rust workspace on Burn: the NCM and a same-size token baseline (`ncm-model`), a decode-speed benchmark (`ncm-bench`), the pretraining data pipeline (`ncm-data`), fine-tuning dataset builders (`ncm-sft`) and `ncm-server`, an OpenAI-compatible inference server |
| [`models/emperor`](models/emperor) | Python project: the retired Qwen LoRA pipeline for Emperor (data, training, GGUF export, eval harness, release). Its eval harness is still used by the other projects |
| [`models/consul`](models/consul) | Python project: the retired Qwen LoRA pipeline for Consul, a critic scored on seeded-defect plans, diffs and reports. Builds on the `emperor` package |
| [`experiments/guided-harness-pilot`](experiments/guided-harness-pilot) | Pilot measuring a small model with and without Imperium's agent loop |
| [`experiments/h1c-delegation`](experiments/h1c-delegation) | A deterministic multi-step delegation task set |
| [`archive`](archive) | Notes on cached data from the earlier model generation (the data itself is local only) |
| [`.github/workflows/checks.yml`](.github/workflows/checks.yml) | CI |

## The NCM

The NCM in [`models/ncm`](models/ncm) is a local encoder that groups tokens into concepts of `k`
tokens, a global backbone over the concepts, and a local decoder that produces the tokens. The
250M config is [`ncm-250m.toml`](models/ncm/configs/ncm-250m.toml), next to
[`tok-250m.toml`](models/ncm/configs/tok-250m.toml) for the token baseline it is compared with.

`ncm-server` is launched the way Imperium launches `llama-server` and serves
`/v1/chat/completions`. It runs with random weights today and loads trained weights once they
exist. See [`models/ncm/runtime/README.md`](models/ncm/runtime/README.md) for the endpoints and
the options that are not implemented.

## Build and run

Each model folder has its own toolchain and a `scripts/check.sh` that CI runs:

```sh
bash models/ncm/scripts/check.sh        # Rust: fmt, clippy, tests, tiny benchmark (CPU)
bash models/emperor/scripts/check.sh    # Python (uv): ruff, pytest, CLI smoke tests
bash models/consul/scripts/check.sh
```

A change that only edits documentation takes a fast path in CI: the `changes` job runs
`.github/scripts/docs-only.sh`, and when every changed file is an added or modified file on its
allow-list (this `README.md`, `archive/README.md`, `experiments/**/*.md`, `models/*/docs/**/*.md`,
`models/ncm/README.md` and `models/ncm/runtime/README.md`, which no build or test reads) and
`checks.yml` passed on the base commit (the pull request's merge base or the commit before a
push, or else the final head of the pull request merged as that commit), the model checks are
skipped. The Emperor and Consul READMEs are not on the list because their packages include them.
Any other change, a base whose checks failed, were cancelled or have not finished, or any error
in the decision runs every check. Before adding a path to the allow-list, check with `git grep`
that nothing embeds, reads or packages it.

To try the server with random weights (CPU):

```sh
cd models/ncm
cargo run --release -p ncm-server -- --arch ncm --random-weights -c 4096 --port 8080
```

The data pipeline, the benchmark and CUDA builds are covered in
[`models/ncm/README.md`](models/ncm/README.md), and the Python pipelines in
[`models/emperor/docs/runbook.md`](models/emperor/docs/runbook.md).

## Data and evaluation

- Pretraining sources are pinned in
  [`models/ncm/configs/data-mix.toml`](models/ncm/configs/data-mix.toml). They need no gated
  access and carry licences that allow training and redistribution; the rules are in the NCM
  README.
- Evaluation sets in `experiments/` and the Python eval harnesses are evaluation data, not
  training data, and are scored deterministically.

## Licence

Apache-2.0. See [`LICENSE`](LICENSE).
