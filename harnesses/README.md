# Emperor and Consul harnesses

Emperor (the root agent) and Consul (the critic) are two Ratio harnesses over one model, Princeps. The design is Imperium-Research `docs/emperor-consul-harnesses/design.md`: revision 2, plus the note for spec draft 0.18.

| Package | Files | What it is |
|---|---|---|
| `consul` | `main.ratio`, `methods.ratio`, `review.ratio` | The critic. A deterministic triage picks a method set for each artifact kind. The methods run in parallel, each in its own frame. Duplicate findings are merged into one critique in the `consul/schema.py` format. A `@turn` entry runs one review per headless turn, for eval H2 |
| `emperor` | `main.ratio` | The root loop: `std:default` plus the design's seven steps. Consul gates every plan change, long briefs are refused, subagent reports go to Consul, and an impasse rule fires after repeated failures |

**Status:**
- Both packages pass `ratio check` with no errors and no warnings, against Ratio main `e451ca0` (spec draft 0.20, pinned in `RATIO_REV`).
- Running the harnesses waits for Imperium's RatioHost (stage 13) and Ratio's language-ready notice.
- The `test` blocks run then, under `imperium harness test`. Some are pure; the rest use the scripted host and the fixtures in `consul.fixtures/`.

## Checking

```bash
cargo install --git https://github.com/Densetsu152637/Ratio --rev "$(cat harnesses/RATIO_REV)" ratio-cli
bash harnesses/scripts/check.sh
```

CI runs the same check (`checks (harnesses)` in `.github/workflows/checks.yml`).

## Consul's methods

Each method answers one critical question in its own frame. The design's table maps each method to its source in the human-reasoning research.

| Method | How it runs | Plans | Diffs | Reports |
|---|---|---|---|---|
| Granularity and order | Deterministic structure checks (acceptance present, steps numbered in order, no unmeasurable criterion), then one model pass | ✓ | | |
| Critical questions by scheme | Model pass | ✓ | | |
| Warrant check | Model pass | ✓ | | ✓ |
| Defeater search | Model pass | ✓ | ✓ | ✓ |
| Counter-model | The model builds failing cases. A case that comes with a command is run when the frame may run commands, and a failing run makes it a checked, high-confidence finding | ✓ | ✓ | |
| Grounding check | Deterministic: every cited URL must be among the given sources. Each claim that cites a given source is checked with `think.verify` against that source's text only | ✓ | ✓ | ✓ |
| Rival hypotheses | The model names the strongest rival, then a two-sided `think.debate` with a `model.judge` judge. Skipped above 12,000 characters | ✓ | | |
| Precedent | Web search plus a model pass. Needs `web_search` | ✓ | | |
| Reproduce | The model only copies out arithmetic and commands. Ratio recomputes the arithmetic, and the frame re-runs up to 3 commands | | ✓ | ✓ |
| Coherence ≠ truth | Model pass | | | ✓ |
| Delta review | Model pass over the earlier critique and the revision. Runs only when `prior` is given | any | any | any |

**What the persona flag does.** `persona` adds the Machiavelli slot to each model-pass method's system prompt. The role text stays the same, so H2 can compare the two arms. In a headless run the persona is on unless the task's `persona` field is `false`.

**How a model-pass method was tested.** The granularity structure checks were emulated in Python on 400 generated plans (seeds 1000–1399):
- They found no false findings on any plan.
- They caught all 85 planted vague-acceptance defects.
- They fired on no other defect class.

## Changes from design revision 2

These are build decisions. The design note in Imperium-Research records them.

1. **Consul's budget.** Revision 2 gave Consul three quarters of one window. A review runs up to eight method frames, each reading the artifact, so that is too small. `review_budget(window)` gives `tokens: window × 6` and `model_calls: 30`. Callers still set it in a call override, because reading the window is an engine effect.
2. **`context: none` for Consul and its methods.** None of them needs a conversation: every model call is a single `model.generate*`. Each call is therefore unanchored, as the design intends.
3. **Stop rule, version 1.** Every chosen method runs once. A low-confidence finding whose basis is judgement cannot block on its own; it is kept as an improvement. Re-running methods is left for after H2 and H2b show which methods earn their cost.
4. **The plan gate needs no new Imperium dispatch mode.** Ratio already has `tools.dispatch` and `tools.refuse`. Reads and `update_plan` are dispatched, other calls are refused as "held for plan review", and the model re-issues them after the critique. Request 1 to Imperium Implementation is withdrawn.
5. **Emperor's role text is a harness notice at the start of each turn.** The Ratio spec does not say how a `@turn` entry with `context: main` sets the main conversation's system prompt. This is an open question to Ratio and Implementation; the notice is the stand-in.
6. **Sampling.** Emperor's frame uses temperature 0 and top-p 0.95. The 0.6 for free-form planning is not split out, because the harness cannot know before a call whether it will plan. Eval H6 decides.
7. **Step 6 reviews `await_tasks` results.** A subagent's report reaches the root through that tool.

## What waits for RatioHost

- Running the `test` blocks, and the H2 run with `--harness consul` (runner: Imperium-Models PR #44, `uv run eval --backend imperium --harness consul`).
- H2b's method ablation. It needs `harness` arguments from a profile; the method list would become a `consul` parameter.
- `--print-prompt --harness` for the hand-off to Princeps. The frozen prompts are the `*_SYSTEM`, `FINDING_RULES`, `PERSONA` and `ROLE` constants.
