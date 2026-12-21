# Protected FisherGate CPU experiment

MODELS-EOT implements the single-row edit in §3.2, Eq. (3), of [Lin Yao, arXiv:2611.34612v1](https://arxiv.org/html/2611.34612v1#S3.SS2). Supply cached, pre-readout activations labeled early derivation, repetitive tail, post-closure, and optionally normal mid-derivation. Supply the gap between the strongest competing logit and the closing token logit for each tail state. The solver uses pooled within-class covariance and an SVD basis spanning the protected means. The gain matches 105% of the third-percentile gap at the mean tail state.

Call verify_edit with a detached float64 output head, the closing token row index, the delta, and a scoring callback. For tied models, explicitly copy the output head away from input embeddings. The callback receives a read-only view and returns two higher-is-better vectors in [0, 1], paired by prompt and ordered identically on both calls. Calibration, validation, and retention examples must be disjoint in model evaluation. This prototype uses a one-percentage-point validation gain, a paired gain-to-standard-error threshold of 1.96, and a two-percentage-point retention margin. Failed checks and scorer exceptions restore the original row. The implementation uses dense CPU linear algebra and retains no checkpoint files.

From this directory with Python 3.10+ and NumPy already available, run:

```sh
python -m unittest discover -s . -p "test_*.py"
```

The synthetic checks exercise a retained edit, a candidate that improves the target but worsens retention, an evaluator exception, and a tail mean entangled with the protected span. In the last case the solver abstains because the class-mean difference has no usable component outside the protected span. The tests have not been run in this task.

## Reproduction status

Partial implementation. Model reproduction is pending. The paper reports 84.2% HumanEval pass@1 on DeepSeek-R1-0528-8B at 1K tokens, with 75.4 ± 9.4% across three of five calibration subsets that passed Stage 4. These figures are author-reported. Our Qwen pass@1, loop rate, mean thinking tokens, and held-out accuracy are pending.

A model run requires a pinned local Qwen checkpoint and tokenizer, a disjoint activation calibration set and recorded evaluation prompts, and the production LOOP-GUARD detector. Use the same generation settings and prompt order across unedited, edited, and LOOP-GUARD arms. Record loop rate, mean thinking tokens, and held-out accuracy per arm. This experiment does not include a checkpoint adapter, prompt corpus, generation harness, or detector integration.
