"""Operators on one completed 32-ID span: level-six pair tables' geometry and scalar order cues.

Offline diagnostics of the historical level-six geometry (N-PAIR), not a trained feature. Every
function takes a whole span; callers pass it only after all 32 IDs are committed.
"""

import numpy as np

SPAN = 32
# The pairs the earlier five levels cannot tell apart in exact arithmetic (signed-detail.md).
AMBIGUOUS_STARTS = (0, 6, 8, 14, 16, 22, 24, 30)
GAIN = 0.25
EARLY_LEVELS = (1, 2, 4, 8, 12)
# Arms of the level-six comparison. Only the signed pairs and their controls are in the pilot.
PAIR_ARMS = ("omission", "mean", "signed", "sham")
CUE_ARMS = ("omission", "mean", "signed", "signed_halves", "sham")


def analysis(kind):
    """16 x 32: what each of the 16 pair codes is chosen to match."""
    rows = np.zeros((SPAN // 2, SPAN))
    for i in range(SPAN // 2):
        second = -0.5 if kind == "signed" and 2 * i in AMBIGUOUS_STARTS else 0.5
        rows[i, 2 * i : 2 * i + 2] = (0.5, second)
    return rows


def synthesis(kind):
    """32 x 16: how a chosen code is added back, before the gain."""
    return np.sign(analysis(kind)).T


def early_projector():
    """Onto what the first five pooling levels already measure of a 32-position block."""
    base = np.eye(SPAN)
    rows = np.array([
        base[i * SPAN // n : ((i + 1) * SPAN + n - 1) // n].mean(axis=0)
        for n in EARLY_LEVELS
        for i in range(n)
    ])
    _, values, basis = np.linalg.svd(rows, full_matrices=False)
    basis = basis[values > 1e-10]
    return basis.T @ basis


def swap(span, start):
    """`span` (IDs or rows) with positions `start` and `start + 1` exchanged."""
    out = np.array(span, copy=True)
    out[[start, start + 1]] = out[[start + 1, start]]
    return out


def reference_id_cue(ids):
    """The serial controls' scalar ordering cue: differences over the ambiguous pairs' IDs."""
    if len(ids) != SPAN:
        raise ValueError("a cue needs a completed span")
    return int(sum(int(ids[i]) - int(ids[i + 1]) for i in AMBIGUOUS_STARTS))


def cue_weights(arm):
    """One unit-length weight per position (the same scale and compute for every arm)."""
    if arm in ("signed", "sham"):
        weights = np.zeros(SPAN)
        for i in AMBIGUOUS_STARTS:
            weights[i], weights[i + 1] = 1.0, -1.0
    elif arm == "signed_halves":
        weights = np.repeat([1.0, -1.0], SPAN // 2)
    elif arm in ("mean", "omission"):
        weights = np.ones(SPAN)
    else:
        raise ValueError(f"unknown cue arm {arm!r}")
    return weights / np.linalg.norm(weights)


def vector_cue(arm, rows):
    """A dim-sized cue of a completed span. Omission and the work-matched sham add nothing."""
    cue = cue_weights(arm) @ rows
    return cue * 0.0 if arm in ("omission", "sham") else cue


def signed_permutation(dim, seed):
    """A fixed orthogonal transform of the feature dimensions."""
    rng = np.random.default_rng(seed)
    matrix = np.zeros((dim, dim))
    matrix[np.arange(dim), rng.permutation(dim)] = rng.choice((-1.0, 1.0), size=dim)
    return matrix
