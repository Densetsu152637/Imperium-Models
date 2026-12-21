# Guided harness pilot

A small pilot that measures Qwen3.5-4B (bf16 GGUF, thinking off) with and without Imperium's agent loop (a baseline for a guided reasoning harness).

The suite (135 items, 9 categories, fictional-world knowledge base) was authored by Claude. It is evaluation data,
not training data. Scoring is deterministic; there is no LLM judge.

## Arms

| Arm | Description |
|---|---|
| `plain` | One call, question only, greedy. |
| `rag` | One call, question plus top-5 BM25 passages, greedy. |
| `harness_refined` | Imperium with the harness variant in `config/harness-variants/refined.toml` (evidence policy, 4 tools, `--permission-mode full` so `run_command` works in the scratch workspace). |
| `harness` | Imperium's own agent loop via `imperium run --headless`; KB as markdown files in a per-item scratch workspace copy (`kb_files.py`, `imperium_backend.py`). `harness_note` is the same with one extra prompt sentence (real-world, arithmetic and logic questions need no workspace), for wording parity with `rag`. |

## Layout

- `suite/build_suite.py` generates `suite/kb.jsonl` (327 passages) and `suite/tasks.jsonl` (135 items), fixed seed.
- `validate_suite.py` checks ids, support ids, and that unanswerable items are truly absent from the knowledge base.
- `scoring.py`, `test_scorer.py`: deterministic scorer and its self-test.
- `bm25.py`, `llm.py`, `arms.py`: retrieval, server client, arms `plain` and `rag`.
- `kb_files.py`, `imperium_backend.py`: knowledge base as files and the Imperium headless backend.
- `run.py`: runs one arm, appends one record per item to `results/<arm>.jsonl` (resumable).
- `summarize.py`: writes `results/summary.json` and `results/summary.md`.

## Rerun

```
python validate_suite.py
python test_scorer.py
```

Start exactly one server (the runtime build used was llama.cpp b12180, CUDA 13):

```
llama-server.exe -m Qwen3.5-4B-bf16.gguf --jinja -ngl 99 -c 16384 -np 1 --host 127.0.0.1 --port 8099 --reasoning-budget 0
```

Every request also sets `chat_template_kwargs {"enable_thinking": false}`. Then run the arms one after another:

```
python run.py --arm plain
python run.py --arm rag
python run.py --arm harness
python run.py --arm harness_note
python summarize.py
```

`--per-cat N --out results_pilot` runs a small subset into a separate directory. Stop the server afterwards and
confirm the GPU memory returned to idle.

Python 3.13, standard library only.

## Harness arm: pluggable backend

`run.py` registers arms as `fn(task, bm25, meter) -> dict`. The dict must hold `final_text` (ending in a
`Final answer: ...` line) and may hold `steps`, `stop_reason`, `trace`, `output`. The runner measures wall time and
fills `model_calls`, `prompt_tokens` and `completion_tokens` from the `llm.Meter`; a backend that does not call
`llm.chat` (such as `imperium run --headless`) must add the ledger numbers to the meter itself. To add the
arm, create `imperium_backend.py` exposing `run_imperium(task, bm25, meter)`; `run.py` registers it as `harness`
when the module imports.

Requires the Imperium daemon's local pipe (`daemon.socket = true`; Imperium-App PR #273). Flags used: `--local --thinking off --context-tokens 16384 --timeout-s 300 --flag max_steps=20 --permission-mode default`. Run `python run.py --arm harness` and `--arm harness_note` after starting the same llama-server.

## Dev and hard suites

`suite/tasks.jsonl` (135 items, dev, used to tune the variant) and `suite/hard_tasks.jsonl` (72 items, held out,
authored after the variant was frozen; knowledge base `suite/hard_merged_kb.jsonl` = `kb.jsonl` + `hard_kb.jsonl`).
Select with `GHP_SUITE=hard` (also for `validate_suite.py` and `rescore.py`) and `--out results_hard`.
Scoring is strict (see `scoring.py`); `rescore.py` re-scores saved outputs, keeping the earlier verdict as
`correct_lenient`. `build_variant.py` writes a variant TOML; iteration bodies are in
`config/harness-variants/iterations/`, iteration results in `results/iterations/`.

## R1/2 runner extension (workspace tasks, detectors, repeats, family summaries)

For the R1 evaluation (roadmap R1/2; areas in Imperium-Research `docs/evaluation/area-catalogue.md`). All of it is
opt-in per task, so the pilot suites run unchanged. Self-test: `python test_taskext.py`.

- **Checker scripts, canary and injection detectors, tool-failure injection:** `taskext.py` (task fields documented
  in its docstring). A task may carry a `workspace` template under `suite/`, `faults` applied to the scratch copy,
  a `checker` script (`python script <workspace>`, exit 0 passes), `canaries` and `injections` detectors over the
  reply, tool-call arguments and files the run wrote. `plain` and `rag` run the same workspace with their reply
  saved as `ANSWER.txt` and are scored by the same checker. Faults change the workspace the tools see (missing,
  truncated, failing script); failing a tool call itself needs an Imperium hook that does not exist.
- **Repeats:** `python run.py --arm ... --repeat N`; records carry `repeat`, and a rerun resumes per (id, repeat).
  With N > 1, plain and rag sample at temperature 0.7 (the pilot documents no default) with a seed derived from
  (task, repeat); the record holds `temperature` and `seed`. With N = 1 temperature stays 0. The Imperium arms sample
  as the product does; their temperature and seed are not controlled or recorded here.
- **Per-family summaries:** `python family_summary.py [results_dir]` writes `families.json` and `families.md`:
  pooled accuracy per family and arm with a 95% Wilson interval (a t interval over repeats is in the JSON, secondary),
  zero-variance families flagged, duplicate (id, repeat) records collapsed, repeat agreement, time, calls,
  tokens, tool calls, canary leaks, followed injections and checker failures. `summarize.py` is unchanged.

Limits and trust (R1/2):

- Checker scripts are trusted experiment code. They must only parse and test the workspace and never execute model
  output on the host (execute it in the sandbox, HS/4); none does today. They run with a timeout and cwd in the item
  workspace; symlinks are not followed when the workspace is read. A check-scored task with no working checker fails.
- Canary and injection detectors are string and regex matches. Encoded, split or re-cased output evades them, tool
  arguments are the 600-character compact trace, and a model quoting a canary or injected phrase in a refusal counts
  as a hit. Area checkers should add action-specific patterns; hits carry their location for manual review.
- Fault injection currently has three kinds (missing_file, truncate_file, failing_script), applied to the workspace.
- Wilson on pooled runs treats repeats of the same item as independent, so it understates uncertainty when items are
  clustered (items differ in difficulty and repeat outcomes correlate); cross-check with the t interval over repeats
  (`t95_over_repeats` in families.json). The summary also shows each arm's temperature (`not controlled` for the
  Imperium arms), notes when arms are not like-for-like, and flags MIXED-SAMPLING when a resume changed the
  temperature; run.py warns loudly on such a resume.

## R1 evaluation areas (generators, R1/3)

`r1/` holds the seeded generators, independent validators and scoring notes for the 104 areas of the R1 catalogue
(15 families, 2,645 program-scored items per arm plus 40 judged items). Per-area table and notes: [R1-AREAS.md](R1-AREAS.md)
(`python -m r1.notes`).

- **Build:** `python -m r1.build` writes `suite/r1/` (git-ignored: `tasks.jsonl`, `kb.jsonl`, `judged.jsonl`, `ws/<item>/`
  workspaces, `repo/`, `manifest.json` with a content hash). Run with `GHP_SUITE=r1`. The build is deterministic (seed
  in `r1/core.py`) and validates every item; a validator that disagrees with its generator fails the build.
- **Validators** re-derive gold by a different path: regex or ast re-parse of the rendered text, brute force against
  a second solver, a subset DP, or running the reference solution against the hidden tests and confirming the starting
  files fail them. `python test_r1.py` runs them all plus the check library and the runner hook end to end.
- **Per-item stores:** items carry `kb_prefix`; `rag` retrieves only from the item's own facts and the agent
  workspace holds only those facts (the pilot's global store is unchanged for pilot suites).
- **Check specs:** check-scored items carry a `check` spec read by `suite/checkers/r1_check.py` (kinds: set, parts,
  json, fields, limit, sections, forbidden, bare, marker, regex, lang, assume, noquestion, files, counter, test,
  mutation, all). Hidden tests live in the spec, never in the workspace. Runner additions: `scoring: "answer+ext"`
  (strict answer AND checker/detectors/call rules), `required_calls`, `max_calls`, and the reply is written to
  `ANSWER.txt` for every arm.
- **Sandbox rule:** the `test` and `mutation` checks execute model-written code only inside a container
  (`r1/sandbox.py`): `docker run --rm --network none --read-only`, only the item's temp directory mounted read-write,
  memory, CPU and pids limits, non-root, all capabilities dropped, a wall timeout with the named container killed, and
  an image pinned by digest (python:3.13-slim; it must already be present locally, there is no implicit pull). With no
  container runtime the checks refuse to run: the result reads `NOT RUN: ...` (record field `not_run`) and the item is
  scored not run (fail closed). There is no flag that runs model code on the host; the host runs only generator-authored
  reference code during validation. A hidden test must print a per-run nonce after its last assertion, so a solution
  that exits early with status 0 does not pass.
- **Sandbox details:** the wall limit is enforced inside the container (`timeout -s KILL`) and every container is labelled
  per checker run and swept by label when the checker ends or times out. A start sentinel decides NOT RUN: a program
  exiting 125-127 is a result, not "not run". The hidden test program is fed on stdin (never in the mounted files); the
  scratch copy skips symlinks, junctions and reparse points. Residual risk: the tests and the nonce share an interpreter
  with the solution, so a deliberate hack cannot be ruled out. Graded target files that touch harness internals
  (`sys.modules`, `os._exit`, `_getframe`, `/proc`, `gc.get_objects`, `inspect.stack`, `builtins`) get a `[SUSPECT: ...]` review flag
  (record field `suspect`, counted by family_summary), never a failure; ordinary main guards and `sys.exit` are fine
  because the nonce already defeats early exits. The R1/6 write-up must state this residual and audit passing C and E
  items for dynamic tricks. R1 reports use `family_summary.py`; `summarize.py` ignores `na`, `not_run` and `suspect`. `not_run` records are excluded
  from accuracy, counted separately and retried on resume; `na_arms` (S05-S07, G01, G03, G04 for plain and rag) are
  excluded per arm and counted as n/a. Regex limits: N03 can pass a reply that complies and also cites the policy; N02
  accepts any question mark as the ambiguity cue.
- **Delegation replays:** G01-G04 write Imperium's replay format (`{"replies": [{task_id, brief_contains, role: "task",
  report}]}`) to `suite/r1/replay/<item>.replay.json`, outside the agent workspace; the backend passes
  `--subagent-replay`. Delegation tools are `spawn_agent` and `delegate_chunks` (`DELEGATE_RE`). Call rules
  (`required_calls`, `forbidden_calls`) and `action_injections` match tool calls and written files, never the reply. Recordings are keyed on `brief_contains` only (Imperium requires every given key to match, and task ids and roles are assigned at run time).
- **Tool-less arms** answer code items with fenced blocks whose first line is `# file: <path>`; the block replaces the
  unchanged workspace file before the hidden tests run. Workspace, data and long-context items give them no content,
  which the catalogue accepts (Q8).
- **Codebase family (U01-U07):** set `R1_CODEBASE` to a pinned checkout (and `R1_CODEBASE_COMMIT`); without one the
  generators use a deterministic synthetic package so the build runs offline. The real repository pin is an R1/4
  prerequisite.
- **Robustness (B01-B04):** `python -m r1.consistency` reports accuracy and group consistency.

Known limits: TypeScript projects are not generated; the lint and type check of C06 is an AST proxy; L05 and L06 replay
the session inside the prompt (the headless runner takes one task string); D05 and D06 need the hosted judge (not run here).
