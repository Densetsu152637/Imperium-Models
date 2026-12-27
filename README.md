# Imperium-Models

Standalone local diffusion image generation is documented in
[models/diffusion](models/diffusion/README.md).

Training code, evaluation harnesses and a local inference runtime for the models behind
[Imperium](https://github.com/Densetsu152637/Imperium-App)'s agent roles.

**Status:** no model has been trained or released yet. The repository holds the code, configs,
tests and data tooling; weights do not exist. When training is done, weights are planned for
Hugging Face under Apache-2.0.

## Direction

- **One model family, Princeps.** A 250M "Princeps-Lite" comes first, and a larger final model
  follows. [`models/cursus`](models/cursus), the home of the Cursus runtime, holds its code.
- **Emperor and Consul are Ratio profiles, not separate models.** Emperor is the root profile
  and Consul the critic profile, both running over the one local model. The profiles live in the
  [Imperium-App](https://github.com/Densetsu152637/Imperium-App/tree/experimental/harnesses)
  repository; the evals that score them stay here.
- **The earlier Qwen3.5 LoRA line is retired.** Emperor (4B and 2B) and Consul (4B and 2B) were
  planned as LoRA fine-tunes of Qwen3.5. Their pipelines remain in `models/emperor` and
  `models/consul` as history and for the shared tooling described below.

## Layout

| Path | Contents |
| --- | --- |
| [`models/cursus`](models/cursus) | Cursus, a Rust workspace on Burn: the retired NCM design and a same-size token baseline (`cursus-model`), a decode-speed benchmark (`cursus-bench`), the pretraining data pipeline (`cursus-data`), fine-tuning dataset builders (`cursus-sft`) and `cursus-server`, an OpenAI-compatible inference server |
| [`models/emperor`](models/emperor) | Python project: the retired Qwen LoRA pipeline for Emperor (data, training, GGUF export, eval harness, release). Its eval harness is still used by the other projects |
| [`models/consul`](models/consul) | Python project: the retired Qwen LoRA pipeline for Consul, a critic scored on seeded-defect plans, diffs and reports. Builds on the `emperor` package |
| [`models/diffusion`](models/diffusion) | Local loopback image-generation service for Imperium, with offline validation of Stable Diffusion and Stable Diffusion XL artifacts |
| [`experiments/guided-harness-pilot`](experiments/guided-harness-pilot) | Pilot measuring a small model with and without Imperium's agent loop |
| [`experiments/h1c-delegation`](experiments/h1c-delegation) | A deterministic multi-step delegation task set |
| [`experiments/models-eot`](experiments/models-eot) | Retired FisherGate end-of-thought experiment; CI runs its synthetic tests |
| [`experiments/princeps-evidence`](experiments/princeps-evidence) | Synthetic Princeps sealed-case, collision and trajectory-scoring instrument; CI runs its tests |
| [`archive`](archive) | Notes on cached data from the earlier model generation (the data itself is local only) |
| [`.github/workflows/checks.yml`](.github/workflows/checks.yml) | CI |

## Cursus

[`models/cursus`](models/cursus) is our own runtime. It currently carries the retired Next Concept
Modelling (NCM) design, kept for the record under
[`cursus-model/src/legacy`](models/cursus/crates/cursus-model/src/legacy) with its configs in
[`configs/legacy`](models/cursus/configs/legacy). The NCM is a local encoder that groups tokens into concepts of `k`
tokens, a global backbone over the concepts, and a local decoder that produces the tokens. The
250M config is [`ncm-250m.toml`](models/cursus/configs/legacy/ncm-250m.toml), next to
[`tok-250m.toml`](models/cursus/configs/legacy/tok-250m.toml) for the token baseline it is compared with.

`cursus-server` is launched the way Imperium launches `llama-server` and serves
`/v1/chat/completions`. It runs with random weights today and loads trained weights once they
exist. See [`models/cursus/server/README.md`](models/cursus/server/README.md) for the endpoints and
the options that are not implemented.

## Build and run

Each model folder has its own toolchain. CI runs a `scripts/check.sh` in each, except
`models/diffusion`, whose tests it runs directly:

```sh
bash models/cursus/scripts/check.sh        # Rust: fmt, clippy, tests, tiny benchmark (CPU)
bash models/emperor/scripts/check.sh    # Python (uv): ruff, pytest, CLI smoke tests
bash models/consul/scripts/check.sh
(cd models/diffusion && python3 -S -m unittest discover -s tests -v)
```

A change that only edits documentation takes a fast path in CI. The `changes` job runs
`.github/scripts/docs-only.sh` (on a pull request, the copy at the base revision, so a pull
request cannot change its own classification). The model checks are skipped only when every
changed file is an added or modified file on its allow-list (this `README.md`,
`archive/README.md`, `experiments/**/*.md`, `models/*/docs/**/*.md`, `models/cursus/README.md` and
`models/cursus/server/README.md`, which no build or test reads) and `checks.yml` passed on the base
commit (the pull request's merge base, or the commit before a push). A base run that finished with
any other result, cancellation aside, means every check runs. Only when no run on the base has
finished, or every finished one was cancelled, do the checks of the pull request merged as the
base, judged on its final head, decide instead. The Emperor and Consul READMEs are not on the
list because their packages include them. The `CI gate` job accepts skipped checks only on the
fast path and is the one check to require. Any other change or any error in the decision runs
every check. `.github/scripts/docs-only-test.sh` tests the script and runs in the `changes` job.
Before adding a path to the allow-list, check with `git grep` that nothing embeds, reads or
packages it.

To try the server with random weights (CPU):

```sh
cd models/cursus
cargo run --release -p cursus-server -- --arch legacy-ncm --random-weights -c 4096 --port 8080
```

The data pipeline, the benchmark and CUDA builds are covered in
[`models/cursus/README.md`](models/cursus/README.md), and the Python pipelines in
[`models/emperor/docs/runbook.md`](models/emperor/docs/runbook.md).

## Data and evaluation

- Pretraining sources are pinned in
  [`models/cursus/configs/data-mix.toml`](models/cursus/configs/data-mix.toml). They need no gated
  access and carry licences that allow training and redistribution; the rules are in the Cursus
  README.
- Evaluation sets in `experiments/` and the Python eval harnesses are evaluation data, not
  training data, and are scored deterministically.

## CI speed

- **Affected models only on a pull request.** The `changes` job also runs
  `.github/scripts/affected.sh` (again the copy at the base revision) and passes the result to the
  check matrix: `models/emperor/**` runs Emperor and Consul (Consul depends on the Emperor
  package), `models/consul/**` runs Consul, `models/cursus/**` runs Cursus, `models/diffusion/**` runs
  diffusion, and `experiments/**`, `archive/**`, `README.md` and `LICENSE` run no model (the
  `changes` job still runs the `experiments/models-eot` tests when that folder changes). Any other path (`.github/`, a root file, a
  new model folder), a push, a manual run or any error runs every model. The `checks (<model>)` jobs of unaffected models are absent from the run, not failed, and the
  `CI gate` accepts the skipped checks when no model is affected. `.github/scripts/affected-test.sh` tests the script and
  runs in the `changes` job.
- **Full run on the release train.** A node pull request into `release/<version>` runs no hosted
  CI. A pull request from `release/<version>` into `main` runs every model, and that run is the
  merge evidence for the pull requests it carries. A push runs nothing, except to the merge train's
  `train/**` branches, which run every model.
- **Caches.** The Python checks use the `uv` cache (`setup-uv`, keyed by the lockfile); the Cursus
  check compiles through `sccache` on the GitHub cache backend and prints its statistics at the
  end of the job.
- **Runners.** All jobs run on GitHub-hosted runners. Routing owner pull requests to local
  self-hosted runners is not set up: the longest job (Cursus, up to 25 minutes cold) is cached and
  the rest finish within minutes. If local runners are registered for this repository later, add
  the guarded owner-pull-request routing from Imperium-App's `docs/11-ci-cd.md` (with its
  `vars.IMPERIUM_LOCAL_RUNNERS != 'off'` kill switch and allow-list guard) rather than a bare
  `runs-on`.

## Licence

Apache-2.0. See [`LICENSE`](LICENSE).
