"""Compare the unedited, edited and loop-guarded arms on identical cases."""

from statistics import fmean

import numpy as np

from calibration import label_positions, solve, subset_probe
from evaluation import _case_seed
from fisher_gate import verify_edit
from prompts import SIZES, splits_sha256
from result import Err, Ok, Result
from traces import generate_trace, measure


PROTOCOL = "models-eot-2.2"
SEED = 11
MAX_TOKENS = 4096
ACCURACY_MARGIN = 0.02
LOOP_DROP = 0.10
THINKING_RATIO = 0.90
ARMS = ("baseline", "edited", "loop_guard")


def _complete(model, case, *, row=None, guarded=False):
    return generate_trace(
        model, case.prompt, seed=_case_seed(SEED, case), max_tokens=MAX_TOKENS,
        row=row, guarded=guarded,
    )


def _score(model, case, **arm):
    return measure(model, _complete(model, case, **arm), case.answer, max_tokens=MAX_TOKENS)


def collect_states(model, cases):
    """Generate calibration completions and gather their labeled states."""
    samples = []
    for case in cases:
        trace = _complete(model, case)
        ids = list(trace.turns[0]) if trace.turns else []
        early, tail, post = label_positions(ids, model.close, trace.detected_at)
        positions = early + tail + post
        if not positions:
            continue
        states, gaps = model.probe(case.prompt, ids, positions)
        first, second = len(early), len(early) + len(tail)
        samples.append((states[:first], states[first:second], states[second:], gaps[first:second]))
    return samples


def build_edit(model, splits) -> Result:
    """Solve for the edit and put it through the paper's verification stage."""
    samples = collect_states(model, splits["calibration"])
    original = model.row()
    probe = subset_probe(samples)
    solved = solve(samples)
    if not any(len(sample[1]) for sample in samples):
        return Err("No calibration completion had a repetitive tail to edit")
    if isinstance(solved, Err):
        return Ok({"row": original, "report": {
            "status": "abstained", "reason": solved.reason, "subset_probe": probe,
        }})

    def score(head):
        return tuple(
            [_score(model, case, row=head[0])["correct"] for case in splits[split]]
            for split in ("validation", "retention")
        )

    head = original[None, :].copy()
    accepted, gain, paired_z, retention_change = verify_edit(head, 0, solved.value, score)
    return Ok({"row": original + solved.value, "report": {
        "status": "accepted" if accepted else "rejected",
        "delta_norm": float(np.linalg.norm(solved.value)),
        "validation_gain": gain,
        # JSON has no infinity: identical paired differences give an infinite z.
        "paired_z": paired_z if np.isfinite(paired_z) else str(paired_z),
        "retention_change": retention_change,
        "subset_probe": probe,
    }})


def summarize(loop_cases, heldout_cases):
    """Aggregate one arm: loop behaviour on ``loop``, accuracy on ``heldout``."""
    loop, held = list(loop_cases.values()), list(heldout_cases.values())
    return {
        "loop_rate": fmean(row["looped"] for row in loop),
        "detection_rate": fmean(row["detected"] for row in loop),
        "capped_rate": fmean(row["capped"] for row in loop),
        "mean_thinking_tokens": fmean(row["thinking_tokens"] for row in loop),
        "heldout_accuracy": fmean(row["correct"] for row in held),
        "heldout_mean_thinking_tokens": fmean(row["thinking_tokens"] for row in held),
        "cases": {**loop_cases, **heldout_cases},
    }


def verdict(edit_status, baseline, edited):
    """Apply the fixed rule: reproduced, partly reproduced or not reproduced."""
    tolerance = 1e-9
    accurate = (
        edited["heldout_accuracy"] - baseline["heldout_accuracy"]
        >= -ACCURACY_MARGIN - tolerance
    )
    if edit_status != "accepted" or not accurate:
        return "not reproduced"
    effects = (
        baseline["loop_rate"] - edited["loop_rate"] >= LOOP_DROP - tolerance,
        edited["mean_thinking_tokens"]
        <= THINKING_RATIO * baseline["mean_thinking_tokens"] + tolerance,
    )
    return ("not reproduced", "partly reproduced", "reproduced")[sum(effects)]


def unqualified(reason, **fields):
    """A report that supports no conclusion."""
    return {
        "protocol": PROTOCOL, "status": "not_qualified", "verdict": None,
        "reasons": [reason], **fields,
    }


def run_comparison(model, splits):
    """Run the protocol and return its report. A failed or short run is not qualified."""
    report = {
        "protocol": PROTOCOL, "status": "not_qualified", "verdict": None, "reasons": [],
        "seed": SEED, "max_tokens": MAX_TOKENS,
        "sample_sizes": {name: len(cases) for name, cases in splits.items()},
        "prompts_sha256": splits_sha256(splits), "arms": {},
    }
    try:
        built = build_edit(model, splits)
        if isinstance(built, Err):
            report["reasons"].append(built.reason)
            return report
        report["edit"] = built.value["report"]
        options = {
            "baseline": {},
            "edited": {"row": built.value["row"]},
            "loop_guard": {"guarded": True},
        }
        for name in ARMS:
            rows = {
                split: {case.id: _score(model, case, **options[name]) for case in splits[split]}
                for split in ("loop", "heldout")
            }
            report["arms"][name] = summarize(rows["loop"], rows["heldout"])
    except Exception as error:  # Boundary: any model failure leaves the run incomplete.
        report["reasons"].append(f"{type(error).__name__}: {error}")
        return report
    if report["sample_sizes"] != SIZES:
        report["reasons"].append("Sample sizes differ from the protocol")
        return report
    report["status"] = "qualified"
    report["verdict"] = verdict(
        report["edit"]["status"], report["arms"]["baseline"], report["arms"]["edited"]
    )
    return report
