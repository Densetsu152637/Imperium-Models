"""Label calibration completions by rule and probe the paper's subset limit."""

import numpy as np

from fisher_gate import fisher_delta
from result import Err, Ok, Result


EARLY, TAIL, POST = 32, 64, 32
SUBSETS = 5


def label_positions(ids, close, detected_at):
    """Return (early, tail, post) generated-token positions for one completion.

    ``detected_at`` is the position of the first loop detection, or None.
    """
    closed = close in ids
    end = ids.index(close) if closed else len(ids)
    early = list(range(min(EARLY, end)))
    if detected_at is not None and detected_at < end:
        tail = range(detected_at, end)
    elif not closed:
        tail = range(end)
    else:
        tail = range(0)
    tail = [position for position in tail if position >= len(early)][-TAIL:]
    post = list(range(end + 1, min(len(ids), end + 1 + POST))) if closed else []
    return early, tail, post


def solve(samples) -> Result:
    """Solve for the row update from per-completion (start, tail, post, gaps) states."""
    groups = [
        [sample[i] for sample in samples if len(sample[i])] for i in range(4)
    ]
    if not all(groups):
        return Err("No early, tail or post-closure state was collected")
    start, tail, post, gaps = (np.concatenate(group) for group in groups)
    try:
        return Ok(fisher_delta(start, tail, post, gaps))
    except (ValueError, np.linalg.LinAlgError) as error:
        return Err(str(error))


def subset_probe(samples):
    """Probe paper limit (i): the 3rd-percentile gap on calibration subsets.

    Each subset leaves out every fifth completion, starting at a different one.
    """
    report = []
    for left_out in range(SUBSETS):
        kept = [sample for i, sample in enumerate(samples) if i % SUBSETS != left_out]
        gaps = [sample[3] for sample in kept if len(sample[3])]
        joined = np.concatenate(gaps) if gaps else np.empty(0)
        solved = solve(kept)
        report.append({
            "left_out": left_out,
            "tail_states": int(joined.size),
            "gap_p3": float(np.percentile(joined, 3)) if joined.size else None,
            "solved": isinstance(solved, Ok),
            "delta_norm": float(np.linalg.norm(solved.value)) if isinstance(solved, Ok) else None,
            "reason": solved.reason if isinstance(solved, Err) else None,
        })
    return report
