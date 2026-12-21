# Consul

> **Retired line.** Consul is no longer a separate model. It is now a harness profile (the
> critic profile) running over Princeps, Imperium's one local model; see the
> [top-level README](../../README.md). This project is the earlier Qwen3.5 LoRA pipeline, kept as
> history.

Training, evaluation, and export for **Consul**, an open-weight critic model for
[Imperium](https://github.com/Densetsu152637/Imperium-App). Consul keeps
[Emperor](https://github.com/Densetsu152637/emperor), Imperium's orchestrator model, in check:
given a plan, a diff or an agent report, it returns ranked findings (location, impact,
confidence, fix or check) and a verdict in a strict JSON result schema.

The base is **Qwen3.5-4B** (Apache-2.0, thinking on by default; only its text model is trained), trained with a **bf16 LoRA** (no QLoRA, no
4/8-bit) and quantised only after training, so it runs on the CPU from system RAM, on the GPU,
or split between them. Consul thinks before it critiques: each training sample keeps the
teacher's reasoning as `reasoning_content` on the assistant turn (Emperor's trainer renders it
as the `<think>` block), and the eval removes the thinking before it scores the answer.

> **Status:** the data, training and evaluation pipeline is implemented and tested without a
> GPU. Nothing has been trained or evaluated on a model yet.

## Layout

| Path | Holds |
| ---- | ----- |
| `src/consul/schema.py`, `prompts.py` | The critique result schema and Consul's system prompt |
| `src/consul/tasks/` | Seeded-defect plans, diffs and reports with recorded ground truth (one module per kind) |
| `src/consul/data.py`, `data_cli.py` | Teacher critiques, schema, citation, ground-truth and judge checks, final set |
| `src/consul/score.py`, `overlap.py` | Scoring a critique against ground truth; held-out vs training overlap |
| `src/consul/eval/` | The held-out harness: C1 (recall, false findings), C3 (format), C2 (citations) |
| `src/consul/pipeline/` | The idle-gated pipeline, a subclass of Emperor's |
| `configs/consul-4b.toml`, `configs/consul-lite-2b.toml` | Consul (Qwen3.5-4B) and Consul Lite (Qwen3.5-2B): recipe, 16K length from the data, VRAM cap, release text |
| `configs/sft.toml` | The earlier single-model recipe (8K, old data layout) |
| `data/`, `runs/`, `outputs/`, `weights/`, `tools/` | Generated locally and ignored by Git |

Training, merge, GGUF export, model cards and the guarded publish are
[Emperor's code](https://github.com/Densetsu152637/emperor) (a git dependency pinned in
`pyproject.toml`), driven by this repository's config.

## Development

```bash
uv sync
bash scripts/check.sh   # what CI runs
uv sync --group data --group train   # data generation and training (multi-GB torch)
```

Emperor installs scripts with the same names (`pipeline`, `eval`, `data`). They hand over to
Consul's through `[tool.emperor.entrypoints]` in `pyproject.toml`, so run the commands from the
repository root.

## Build the model

The data is made on hosted models by default: the teacher is `deepseek-v4-pro` (thinking) on
DeepSeek's API and the judge `kimi-k3.1-pro` on Moonshot's, with Emperor's hosted runner
(`configs/hosted.toml`: models, rates with their source pages, budget caps; keys from the OS
credential store through `keyring`, service `emperor`, usernames `deepseek` and `moonshot`).
DeepSeek's terms (Open Platform Terms of Service, section 4.2) allow using its outputs for
"training other models (such as model distillation)". Training runs on this machine.

```powershell
uv run hosted --data-dir data/hosted-1 --run-dir runs/hosted-1 --detach   # start or resume
Get-Content runs/hosted-1/status.json                                      # progress and spend
New-Item runs/hosted-1/STOP                                                 # stop cleanly
```

Rule: DeepSeek generation runs only in its discounted off-peak hours (outside 01:00-04:00 and
06:00-10:00 UTC on weekdays; all weekend). That is the default: at a peak boundary requests in
flight finish, no new DeepSeek call starts, and the run resumes by itself (`status.json` shows
phase `waiting_offpeak` and `resume_at_utc`). Peak hours need the explicit `--allow-peak`.

The local fallback below (`pipeline`) runs everything on this machine: the teacher
(gpt-oss-120b, Apache-2.0) and the judge (Qwen3.8-27B) are local open-weight models behind
`llama-server`, and no Claude, Anthropic or OpenAI API generates or judges data either way.

```powershell
# Start the whole build in the background (writes runs/<timestamp>/ and returns at once).
uv run --group data --group train pipeline --detach
# Same, but the user is asleep: ignore the idle gate.
uv run --group data --group train pipeline --detach --asleep
# Watch it, stop it cleanly, or continue a run.
Get-Content runs/<timestamp>/pipeline.log -Wait
New-Item runs/<timestamp>/STOP
uv run --group data --group train pipeline --detach --resume runs/<timestamp>
# Export GGUF files and write cards for a run that finished training.
uv run --group data --group train pipeline --detach --resume runs/<timestamp> --only export --only card
```

Phases (`--skip` and `--only` take these names): `prompts` (training tasks and a held-out set
checked against them for overlap), `generate` (teacher critiques with their reasoning; a reply
without reasoning is rejected as `empty_reasoning`), `judge` (ground-truth check plus local
judge, which sees only the critique), `filter`, `train` (bf16 LoRA, resumable, fits into free
VRAM and system RAM), `merge`, `export` (bf16 and Q8_0, Q6_K, Q4_K_M GGUF), `eval` (the
held-out harness against a `llama-server` started with `--fit on`), `card`. The idle gate, STOP file, pauses and options
are those of Emperor's pipeline (see its README); `--prompts N` sets the training tasks,
`--eval-tasks N` and `--eval-seed S` the held-out set, and `--generate-reasoning-effort`
(default `medium`; low gave too little reasoning to learn from) the teacher's effort while it writes critiques. The
teacher is gpt-oss-120b; the judge is Qwen3.8-27B (`--judge-gguf`, another model family) on its own
llama-server, never beside the teacher, at `--judge-reasoning-effort`, thinking only with
`--judge-thinking` (off by default for Consul: in a pilot its verdicts matched thinking on
all ten critiques at a thirteenth of the time). Consul has no retry rounds.

Steps can also be run alone: `uv run data {tasks,heldout,generate,judge,filter,report}`,
`uv run --group train train {show,fit,merge}`, `uv run release {export,card,publish}`.

## Evaluation

```bash
uv run data tasks --count 2000 && uv run data heldout --count 60
uv run eval --dry-run                      # reference critiques, no model: must score 1.0
uv run eval --model llamacpp:consul --base-url http://127.0.0.1:8080/v1 --output runs/eval.json
```

| Metric | Goal | Scored as |
| ------ | ---- | --------- |
| `defect_recall` | C1 | Share of seeded acceptance-changing defects found (target 0.80) |
| `false_findings` | C1 | Share of acceptance-changing findings matching no seeded defect (at most 0.15) |
| `format` | C3 | Share of answers that parse and validate against the schema (0.98) |
| `citations` | C2 | Share of cited URLs that appear in the provided context (0.90); the full precedent-and-link judge is future work |
| `loop` | C4 | TODO: delta-review convergence |

The model's `<think>...</think>` block (or a dangling one, if it was cut off) is removed before
the answer is parsed, and `--max-tokens` (default 16384) leaves room for the thinking.

A finding identifies a seeded defect when its location points at the defect and its text uses
one of the defect's keywords; critiques that word a defect very differently are missed, so
recall is a lower bound. The eval refuses to run if the held-out tasks overlap the training
tasks.

### Through Imperium (held-out critic eval)

`--backend imperium` asks Consul through Imperium's headless agent loop (`imperium run --headless
--json`) instead of calling the endpoint directly, so the result counts for the harness, not just
the weights.

```bash
uv run data heldout --count 240
uv run eval --backend imperium --imperium <path to imperium> --root-model http://127.0.0.1:8080/v1 \
  --model llamacpp:<served name> [--harness consul] [--no-persona] --output runs/h2.json
```

- **Labels.** Without `--harness` the stock loop runs with `CONSUL_SYSTEM` as a prompt overlay:
  the report's `backend` is `imperium-overlay`, which measures the prompt. With `--harness consul`
  (the Ratio harness in Imperium-App `harnesses/consul`, once Imperium runs Ratio) it is
  `imperium-harness:consul`. The two are never pooled.
- **Plan only.** Every run is in `plan` permission mode, where Imperium refuses edits, commands
  and any tool that would ask; no other mode is accepted, and `extra_args` may not change it
  (headless runs are sandbox-only). Each task runs in an empty scratch workspace,
  passed as a task file (`id`, `prompt`, `persona`) so no command line grows too long.
- **Failures.** A run with a nonzero exit, an exit reason other than `completed`, an `error`, an
  empty reply, unreadable output, a timeout, or an executable that will not start is counted in
  `tasks_failed`, never scored as an answer, and the eval exits 1.
- **Report fields.** `imperium` holds the settings that reproduce the run: every
  `ImperiumSettings` field, the backend label, the executable's path and `--version`,
  `overlay_sha256` (the overlay's hash, or null with a harness), and the held-out file and its
  sha256 (the set is seeded). `runs` lists, per task: `task_id`, `exit_code`, `exit_reason`,
  `prompt_hash`, `engine` (Imperium's version and commit), `prompt_tokens`, `completion_tokens`
  and `error`. `runs_by_exit_reason` counts them. `metrics_completed` repeats the metrics over
  the `tasks_completed` tasks only, so a failed run does not read as a missed defect; the gates
  are judged on `metrics`, over all tasks.
- `--no-persona` needs `--harness`: the overlay has no persona slot, so it is refused there.
- `--workers N` asks N tasks at once (the report records `workers`); keep N at most the server's
  `-np` slots, since a queued request's wait counts against its timeout. Results, `tasks` and
  `runs` keep the task order whatever the worker count, and a task that crashes fails alone.
- `--dry-run` with `--backend imperium` is refused: the dry run replays reference critiques and
  never calls Imperium.

## Licence

[Apache-2.0](LICENSE)
