# Emperor and Consul harnesses

Emperor (the root agent) and Consul (the critic) are two Ratio harnesses over one model, Princeps. The design is Imperium-Research `docs/emperor-consul-harnesses/design.md`: revision 2, plus the note for spec draft 0.18.

| Package | Files | What it is |
|---|---|---|
| `consul` | `main.ratio`, `methods.ratio`, `review.ratio` | The critic. A deterministic triage picks a method set for each artifact kind. The methods run in parallel, each in its own frame. Duplicate findings are merged into one critique in the `consul/schema.py` format. A `@turn` entry runs one review per headless turn, for eval H2 |
| `emperor` | `main.ratio` | The root loop: `std:default` plus the design's seven steps. Consul gates every plan change, long briefs are refused, subagent reports go to Consul, and an impasse rule fires after repeated failures |
| `aedile` | `main.ratio` | A subagent implementer (the user's Aedile and Faber roles merged). It states its checks, plans, builds and verifies, then reports in three parts: done, verified and not done. Its `code` craft runs the brief's `Check:` command, as untrusted text under the subagent's own permissions, until it passes, at most 3 more rounds. The report is `ok` only when that check last passed, so it never takes the model's word. A question for the dispatcher is raised the moment the model asks it. The craft is chosen from the brief, or by an `aedile-code` agent file |
| `apparitor` | `main.ratio` | A subagent strict executor (the user's Apparitor and Lictor roles merged). It runs only the tools on its brief's `Tools:` line and refuses any other call. Its reply must meet the brief's `Output:` format (json, lines or text), with one retry |
| `quaestor` | `main.ratio` | A subagent for data, arithmetic and audit. The model copies out the arithmetic behind its answer, and Ratio recomputes it to the precision each result is written with. The report is `ok` only when the final answer is the last step's computed result. Wrong steps go back to the model, at most twice. Every report ends with the frame's tokens, model calls and tool calls |

**Status:**
- All six packages (the five harnesses and the driver's scenarios) pass `ratio check` with no errors and no warnings, against Ratio v0.3.0 (`8573803`, spec draft 0.23, stage 12, pinned in `RATIO_REV`).
- **Consul runs.** The Rust driver in `driver/` runs Consul on Ratio's scripted host, and 16 tests pass. They cover the `critic` adapter (passing, blocking, incomplete), and the clean-plan accept, each method running in its own frame, the persona slot, a planted finding, an invented citation being dropped, a blank finding being dropped, grounding at the claim, a claim its own source refutes, recomputed arithmetic, failed methods, delta rounds, and an H2 reply that validates against `consul/schema.py`.
- **Emperor's plan gate runs.** Its decisions are pure, and 13 gate cases pass.
- **The worker harnesses' decisions run.** 28 cases pass for Aedile, Apparitor and Quaestor. Their design is Imperium-Research `docs/emperor-consul-harnesses/worker-harnesses.md`. These cases found a real bug: `re.replace` replaces only the first match, so a bold `**Final answer:**` was missed. Quaestor and Apparitor now use `re.replace_all`.
- **The loops do not run yet.** Emperor's and the workers' loops need conversation `model.chat` and `model.loop`, which arrive with RatioHost (stage 13). So does running anything inside Imperium.
- **The `test` blocks are not run yet.** They wait for a Ratio test runner. The driver covers the same behaviours now.

## Checking

```bash
cargo install --git https://github.com/Densetsu152637/Ratio --rev "$(cat harnesses/RATIO_REV)" ratio-cli
bash harnesses/scripts/check.sh     # ratio check, then the driver's scripted-host tests
```

CI runs the same steps in `checks (harnesses)` (`.github/workflows/checks.yml`).

**How the driver works.**
- `driver/drive/main.ratio` holds scenario functions that call Consul with fixed inputs.
- `driver/tests/*.rs` run each scenario on Ratio's `ScriptedHost`, then check what it returns and the system prompt of every model call.
- The host answers model calls in the order they are made. That order follows Ratio's deterministic scheduler, so every test that routes replies by position asserts that order first, so a change in Ratio's scheduling fails loudly instead of misrouting replies.

**Consul as `std:consul_escalation`'s critic.** That package takes its critic from a setting, which was the user's choice. `user:consul.critic` is the adapter it loads, with type `harness(Untrusted<Str>, Untrusted<Str>, Str) -> Untrusted<Critique>`: the work, the goals and the kind (`"result"` or `"plan"`), returning Ratio's `Critique`. The mapping:
- an acceptance-changing finding with high confidence is a `blocker`;
- any other acceptance-changing finding is `major`;
- the rest are `minor`;
- the review passes only when it is complete, accepts, and has nothing above `minor`.

Consul's own alias for its critique type is now `Review`, so it no longer shadows Ratio's `Critique`.

**Role text.** Emperor and the three workers set `system_append: prompt { system ROLE }` (Ratio v0.3.0). The host keeps the engine's own system prompt, with its policy, memory and skills layers, and appends the role text after it. That replaces the earlier per-turn notice.

## Consul's methods

Each method answers one critical question in its own frame. The design's table maps each method to its source in the human-reasoning research.

| Method | How it runs | Plans | Diffs | Reports |
|---|---|---|---|---|
| Granularity and order | Deterministic structure checks (acceptance present, steps numbered in order, no unmeasurable criterion), then one model pass | ✓ | | |
| Critical questions by scheme | Model pass | ✓ | | |
| Warrant check | Model pass | ✓ | | ✓ |
| Defeater search | Model pass | ✓ | ✓ | ✓ |
| Counter-model | Model pass: the model builds the cases in which the artifact fails. Running a case's command waits for a sandbox | ✓ | ✓ | |
| Grounding check | Deterministic: every cited URL must be one of the given sources, compared as whole URLs with trailing punctuation removed. The finding is placed at the claim or step the URL sits in. Each claim that cites a given source is checked with `think.verify` against that source's text only | ✓ | ✓ | ✓ |
| Rival hypotheses | The model names the strongest rival, then a two-sided `think.debate` with a `model.judge` judge. A lost debate is an improvement and never blocks on its own. Skipped above 12,000 characters | ✓ | | |
| Precedent | Web search plus a model pass. Needs `web_search`. Never runs headless: live search results are not reproducible, and headless findings may cite only the task's sources | ✓ | | |
| Reproduce | The model only copies out the arithmetic, and Ratio recomputes it. Runs when the artifact has numbers. Re-running commands waits for a sandbox | | ✓ | ✓ |
| Coherence ≠ truth | Model pass | | | ✓ |
| Delta review | Model pass over the earlier critique and the revision. Runs only when `prior` is given. Earlier findings the revision does not resolve keep their ids. New findings in round N are numbered `rNf1`, `rNf2`, ..., and a new finding that repeats a standing one is dropped | any | any | any |

**What the persona flag does.** `persona` adds the Machiavelli slot to each model-pass method's system prompt. The role text stays the same, so H2 can compare the two arms. In a headless run the persona is on unless the task's `persona` field is `false`.

**Every finding is checked against the format.** A finding with a blank location, impact or fix is dropped, because `schema.py` refuses blank fields. A cited URL is kept only if it is exactly one of the given sources, so a model can never add a citation. A source finding left with no source becomes judgement.

**Failures never pass as accepts.** A method that fails is listed in the critique's `failed` field. The `@turn` entry then raises instead of replying, so the H2 runner counts the task in `tasks_failed`. Emperor treats a failed or incomplete review as open, and its notice says the plan is unreviewed.

**The deterministic checks, emulated in Python** on generated H2 tasks (seeds 1000–1399):

| Check | Tasks | False findings on clean tasks | Planted defects hit |
|---|---|---|---|
| Granularity structure checks | 400 plans | 0 | all 85 vague-acceptance defects; no other class |
| Grounding URL check | 400 each of plans, diffs and reports | 0 | all 84 fabricated citations, each at the defect's own location |

## Changes from design revision 2

These are build decisions. The design note in Imperium-Research records them.

1. **Consul's budget.** Revision 2 gave Consul three quarters of one window. A review runs up to eight method frames, each reading the artifact, so that is too small. `review_budget(window)` gives `tokens: window × 6` and `model_calls: 30`. Callers still set it in a call override, because reading the window is an engine effect.
2. **`context: none` for Consul and its methods.** None of them needs a conversation: every model call is a single `model.generate*`. Each call is therefore unanchored, as the design intends.
3. **Stop rule, version 1.** Every chosen method runs once. A low-confidence finding whose basis is judgement cannot block on its own; it is kept as an improvement. Re-running methods is left for after H2 and H2b show which methods earn their cost.
4. **The plan gate needs no new Imperium dispatch mode.** Ratio already has `tools.dispatch` and `tools.refuse`. Reads and `update_plan` are dispatched, other calls are refused as "held for plan review", and the model re-issues them after the critique. Request 1 to Imperium Implementation is withdrawn.
5. **Emperor's role text is a harness notice at the start of each turn, for now.** Ratio answered the open question: from stage 12 (spec draft 0.21), an entry's `system:` with `context: main` replaces the main conversation's system prompt. Imperium applies it from RatioHost stage 13. Once both land, `ROLE` moves to `system: context.system_default() + ROLE`.
6. **Sampling.** Emperor's frame uses temperature 0 and top-p 0.95. The 0.6 for free-form planning is not split out, because the harness cannot know before a call whether it will plan. Eval H6 decides.
7. **Step 6 reviews `await_tasks` results** of at least 200 characters; shorter texts are status lines. The goals are the briefs Emperor gave this turn, else the plan's goal. Emperor cannot tell which step a report belongs to, so it does not run the step's own check first; the role text asks the model to.
8. **The plan gate ignores status-only updates.** The gate compares plan shapes: goal, step titles, dependencies, checks and assumptions, but not step statuses. It works out the shape the reply's last `update_plan` would store from the call's own arguments, under Imperium's replace semantics (a field left out becomes empty). It holds the other calls only when that shape differs from the current one. So resending the plan with one step ticked off holds nothing and costs no review. An update that drops the goal, a dependency or a check is a change and is reviewed. Every call is still dispatched in order, so each result follows its call. After the last round nothing is held, because no critique would follow.
9. **Briefs are bounded** for `spawn_agent`, `delegate_chunks`, `queue_agent` and `steer_agent`, across their brief, prompt, message, text and instructions fields.
10. **No commands run.** Headless runs are plan-only, and Imperium refuses every command in plan mode. An eval workspace is also empty, so a failing command there would prove nothing. Counter-model and reproduce therefore don't run commands until a sandbox exists.
11. **Grounding checks URLs only.** Checking cited paths and symbols waits for workspaces that hold files.
12. **Method forms.**
    - Critical questions is a plain model pass with the scheme questions in its prompt, not `think.critique` with a `think.rubric` rubric.
    - The rivals judge is `model.judge` with a goal rubric, not the warrant check.
    - Counter-model does not hand its cases to reproduce.

    These can be revisited after H2b.
13. **No `@task` entries yet.** Emperor runs as the root. Subagents use their own harness, for example `std:consul_escalation`, which already reviews with a critic.
14. **The model is `princeps`.** Consul's frame names the model table id `princeps`. For H2 on the Qwen stand-in, the model table must map `princeps` to the stand-in, or the run must override the model. Otherwise every method fails, and the run is counted as failed.

## What waits for RatioHost

- Running the `test` blocks, and the H2 run with `--harness consul` (runner: Imperium-Models PR #44, `uv run eval --backend imperium --harness consul`).
- H2b's method ablation. It needs `harness` arguments from a profile; the method list would become a `consul` parameter.
- `--print-prompt --harness` for the hand-off to Princeps. The frozen prompts are the `*_SYSTEM`, `FINDING_RULES`, `PERSONA` and `ROLE` constants.
