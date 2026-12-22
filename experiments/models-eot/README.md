# Protected FisherGate experiment

**Status: retired.** The Qwen3 comparison described below was never run on a real model, and the owner dropped it on 2026-12-22. There are no results, so nothing may be claimed about loop rate, thinking tokens or accuracy. The code stays because its synthetic tests exercise the edit solver and the paired report. If the question returns, ask it on Princeps and review [PROTOCOL.md](PROTOCOL.md) again before any run.

MODELS-EOT implements the single-row edit in §3.2, Eq. (3), of [Lin Yao, arXiv:2611.34612v1](https://arxiv.org/html/2611.34612v1#S3.SS2). Supply cached, pre-readout activations labeled early derivation, repetitive tail, post-closure, and optionally normal mid-derivation. Supply the gap between the strongest competing logit and the closing token logit for each tail state. The solver uses pooled within-class covariance and an SVD basis spanning the protected means. The gain matches 105% of the third-percentile gap at the mean tail state.

Call verify_edit with a detached float64 output head, the closing token row index, the delta, and a scoring callback. For tied models, explicitly copy the output head away from input embeddings. The callback receives a read-only view and returns two higher-is-better vectors in [0, 1], paired by prompt and ordered identically on both calls. Calibration, validation, and retention examples must be disjoint in model evaluation. This prototype uses a one-percentage-point validation gain, a paired gain-to-standard-error threshold of 1.96, and a two-percentage-point retention margin. Failed checks and scorer exceptions restore the original row. The implementation uses dense CPU linear algebra and retains no checkpoint files.

From this directory with Python 3.10+ and NumPy already available, run:

```sh
python -m unittest discover -s . -p "test_*.py"
```

The synthetic checks exercise a retained edit, a candidate that improves the target but worsens retention, an evaluator exception, and a tail mean entangled with the protected span. In the last case the solver abstains because the class-mean difference has no usable component outside the protected span. The tests have not been run in this task.

## Reproduction status

Partial implementation. Model reproduction is dropped, not pending: no Qwen pass@1, loop rate, mean thinking tokens or held-out accuracy was measured, and none will be reported from this directory. The paper reports 84.2% HumanEval pass@1 on DeepSeek-R1-0528-8B at 1K tokens, with 75.4 ± 9.4% across three of five calibration subsets that passed Stage 4. These figures are author-reported and were not checked here.

## Three-arm comparison

[PROTOCOL.md](PROTOCOL.md) fixes the arms, prompt sets, sample sizes, metrics,
loop rule and verdict, and gives the command. `run.py` automates the steps below.
The comparison is dropped and no model run has been made or will be; the steps are kept for reference only.

## Optional Qwen3 model run

Use an existing unquantized Qwen3 Transformers snapshot with safetensors and a local tokenizer, plus an installed PyTorch and Transformers environment that supports Qwen3 and min-p sampling. Record the exact dependency versions used. The adapter runs on CPU in float32 by default, which can require substantial RAM, or on CUDA with `device="cuda"` and an explicit `dtype` of `float16` or `bfloat16`. A requested device or type that is not available is an error; there is no fallback. It does not load GGUF or Qwen variants with another Transformers architecture.

1. Pin the full snapshot revision and content digest from a trusted local copy. Pass both and the snapshot directory to Qwen3. The adapter checks the revision directory name and recomputes the digest before loading. The snapshot digest identifies local content and does not independently verify its upstream provenance.
2. Pin a local JSON manifest by SHA-256 and load it with load_manifest. Its four keys are calibration, validation, retention, and loop. Each value is a list of objects with id, prompt, and optional answer. Validation needs at least two examples. Validation and retention require reference answers. Duplicate IDs and normalized prompt text across or within splits are rejected.
3. Record and label calibration-only completions. Pass the prompt, generated IDs, and zero-based generated-token positions to probe. Each state is from the position immediately preceding the labeled token. Concatenate states by label and pass the tail gaps to fisher_delta.
4. Pass a one-row float64 matrix from adapter.row() to verify_edit with row index zero. Use its scorer callback to generate validation and retention outcomes via adapter.generate(..., row=head[0]). The model adapter restores its own original readout after every generation. Report a rejected candidate as rejected.
5. Pass three runner callbacks to paired_report for baseline, accepted edit, and production LOOP-GUARD. Each callback takes a Case plus seed and max_tokens and returns an Outcome. Use the same answer scorer and loop detector across arms. Count generated reasoning tokens before the first closing token, or all generation tokens if it never arrives, excluding terminal EOS. The LOOP-GUARD arm needs the production intervention as well as detector output. The report returns per-case outcomes and per-arm aggregates.

The published Qwen3 sampling settings come from the [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-32B/blob/c36b7534bc7164e32375e869644e3f5fee30218f/README.md). The recorded prompt corpus, calibration labels, production detector and intervention are still required. Synthetic fixtures exercise the callback contracts without importing Transformers.

## Pairing token generators

For short exact-answer tasks, construct `TokenScorer` from `token_scoring.py` with
`adapter.close`, a frozen set of all terminal EOS IDs from the generation settings,
`adapter.tokenizer.decode` and a detector accepting a tuple of completion IDs and
returning a boolean. The detector receives the full completion excluding terminal
EOS, including any final answer. Wrap a stateful detector to reset it per call.
Each generator receives the prompt string and keyword arguments `seed` and
`max_tokens`. Return only generated IDs, including any terminal EOS within budget.

Use this wiring with a pinned manifest, a one-row head and a supplied
`guard_generate` that runs the actual intervention on the unedited model.
The example has not been run against a model.

```python
from functools import partial
from evaluation import paired_report, score_vectors
from fisher_gate import verify_edit
from token_scoring import TokenScorer

head = adapter.row()[None, :]
scorer = TokenScorer(adapter.close, eos_ids, adapter.tokenizer.decode, detect)

def edited_runner(head):
    return scorer.runner(partial(adapter.generate, row=head[0]))

def score(head):
    return score_vectors(splits, edited_runner(head), seed=seed, max_tokens=budget)

accepted, gain, paired_z, retention_change = verify_edit(head, 0, delta, score)
if accepted:
    report = paired_report(
        splits, scorer.runner(adapter.generate), edited_runner(head),
        scorer.runner(guard_generate), seed=seed, max_tokens=budget,
    )
```

The scorer decodes everything after the first closing token and compares it
case-sensitively with the reference after trimming surrounding whitespace.
Missing closure or an empty answer counts as incorrect. Unlabeled loop cases
have `correct=None`. Code execution, numeric equivalence and free-form grading
need separate scoring rules. Retention scores influence edit acceptance, so
the same retention cases cannot establish independent post-selection accuracy.
Record detector and intervention versions alongside the seeds and token budget.
