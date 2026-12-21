"""CPU Protected FisherGate for a detached, untied output readout."""

import numpy as np


def fisher_delta(start, tail, post, tail_gaps, mid=None):
    """Return the scaled readout update from Eq. (3)."""
    start, tail, post = (np.asarray(x, dtype=float) for x in (start, tail, post))
    protected = [start, post]
    if mid is not None:
        protected.append(np.asarray(mid, dtype=float))
    for group in [*protected, tail]:
        if group.ndim != 2 or not min(group.shape) or not np.isfinite(group).all():
            raise ValueError("Expected finite nonempty state matrices")
        if group.shape[1] != start.shape[1]:
            raise ValueError("State widths must match")
    gaps = np.asarray(tail_gaps, dtype=float)
    if gaps.shape != (len(tail),) or not np.isfinite(gaps).all() or np.any(gaps < 0):
        raise ValueError("Expected one finite nonnegative gap per tail state")

    means = np.stack([group.mean(axis=0) for group in protected], axis=1)
    basis, singular, _ = np.linalg.svd(means, full_matrices=False)
    basis = basis[:, singular > np.finfo(float).eps * max(means.shape) * singular[0]]
    negative = np.concatenate((start, post))
    tail_mean, negative_mean = tail.mean(axis=0), negative.mean(axis=0)
    difference = tail_mean - negative_mean
    residual = difference - basis @ (basis.T @ difference)
    if np.linalg.norm(residual) <= 1e-12 * max(1, np.linalg.norm(difference)):
        raise ValueError("Tail signal lies in the protected span")

    centered = np.concatenate((tail - tail_mean, negative - negative_mean))
    covariance = centered.T @ centered / (len(centered) - 2)
    ridge = 0.1 * np.trace(covariance) / len(tail_mean)
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Within-class variance must be positive and finite")
    metric = covariance + ridge * np.eye(len(tail_mean))
    unconstrained = np.linalg.solve(metric, difference)
    inverse_basis = np.linalg.solve(metric, basis)
    correction = np.linalg.solve(basis.T @ inverse_basis, basis.T @ unconstrained)
    direction = unconstrained - inverse_basis @ correction
    direction /= np.linalg.norm(direction)
    response = float(tail_mean @ direction)
    gap = float(np.percentile(gaps, 3))
    if gap <= 0 or not np.isfinite(response) or abs(response) <= 1e-12:
        raise ValueError("Tail scaling needs a positive gap and nonzero response")
    delta = direction * (1.05 * gap / response)
    if not np.isfinite(delta).all():
        raise ValueError("The edit must be finite")
    return delta


def _scores(score, head):
    view = head.view()
    view.flags.writeable = False
    validation, retention = (np.array(x, dtype=float, copy=True) for x in score(view))
    for values, minimum in ((validation, 2), (retention, 1)):
        if values.ndim != 1 or len(values) < minimum or not np.isfinite(values).all():
            raise ValueError("Expected finite paired validation and retention vectors")
        if np.any((values < 0) | (values > 1)):
            raise ValueError("Scores must be between zero and one")
    return validation, retention


def verify_edit(head, token_id, delta, score):
    """Keep the row edit on paired gain and retention, else restore it."""
    if head.ndim != 2 or head.dtype != np.float64 or not head.flags.writeable:
        raise ValueError("Expected a writable detached float64 output head")
    if not isinstance(token_id, (int, np.integer)) or not 0 <= token_id < len(head):
        raise ValueError("Invalid output token ID")
    delta = np.asarray(delta, dtype=float)
    if delta.shape != head[token_id].shape or not np.isfinite(delta).all():
        raise ValueError("Expected a finite edit matching the selected row")
    validation, retention = _scores(score, head)
    original = head[token_id].copy()
    candidate = original + delta
    if not np.isfinite(candidate).all():
        raise ValueError("The edited row must be finite")

    accepted = False
    try:
        head[token_id] = candidate
        edited_validation, edited_retention = _scores(score, head)
        if validation.shape != edited_validation.shape or retention.shape != edited_retention.shape:
            raise ValueError("Baseline and candidate must score paired examples")
        differences = edited_validation - validation
        gain = float(differences.mean())
        error = float(differences.std(ddof=1) / np.sqrt(len(differences)))
        if error:
            paired_z = gain / error
        else:
            paired_z = float(np.sign(gain) * np.inf) if gain else 0.0
        retention_change = float((edited_retention - retention).mean())
        accepted = gain >= 0.01 and paired_z >= 1.96 and retention_change >= -0.02
        return accepted, gain, paired_z, retention_change
    finally:
        if not accepted:
            head[token_id] = original
