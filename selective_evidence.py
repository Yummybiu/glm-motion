"""Matched two-image question changes. Positive scores mean the property holds.

For each source, assemble rows ++,+-,-+,-- using one fixed positive and
negative observation per slot. Columns ask about the first and second image.
Mirror blocks and repeated images are dependent. Do not count them as videos.
"""
from __future__ import annotations

import numpy as np


def contrasts(scores):
    """Return target positive/negative and distractor positive/negative pairs.

    Each matrix has shape (blocks, 4). The first two entries query slot 1,
    the last two query slot 2. The unmodified slot stays fixed in a comparison.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 3 or s.shape[1:] != (4, 2) or not len(s):
        raise ValueError("expected nonempty (blocks, 4, 2)")
    if not np.isfinite(s).all():
        raise ValueError("invalid score")
    a, b = s[:, :, 0], s[:, :, 1]
    return (
        np.column_stack((a[:, [0, 1]], b[:, [0, 2]])),
        np.column_stack((a[:, [2, 3]], b[:, [1, 3]])),
        np.column_stack((a[:, [0, 2]], b[:, [0, 1]])),
        np.column_stack((a[:, [1, 3]], b[:, [2, 3]])),
    )


def audit(scores):
    """Strict counts, with ties treated as unresolved. No threshold fitting."""
    pos, neg, other_pos, other_neg = contrasts(scores)
    s = np.asarray(scores, dtype=float)
    gold = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    ok = s * gold > 0
    target = pos - neg
    other = other_pos - other_neg
    fixed = np.array([1, -1, 1, -1])
    # Comparing the mixed pairs removes an additive per-question offset.
    direction = (s[:, 1] - s[:, 2]) * [1, -1]
    return dict(
        blocks=len(s),
        correct=int(ok.sum()),
        ties=int((s == 0).sum()),
        mixed_both=int(ok[:, 1:3].all(axis=2).sum()),
        same_both=int(ok[:, [0, 3]].all(axis=2).sum()),
        all_eight=int(ok.all(axis=(1, 2)).sum()),
        mixed_rank_both=int((direction > 0).all(axis=1).sum()),
        interaction_positive=int((direction.sum(axis=1) > 0).sum()),
        target_direction=int((target > 0).sum()),
        target_both=int(((pos > 0) & (neg < 0)).sum()),
        distractor_both=int(((other_pos * fixed > 0) & (other_neg * fixed > 0)).sum()),
        distractor_flips=int((other_pos * other_neg < 0).sum()),
        target_abs=float(np.abs(target).mean()),
        distractor_abs=float(np.abs(other).mean()),
    )


def additive_control(scores, groups):
    """Remove image-dependent question effects while preserving mean scores.

    Each row is one observation answering the same two binary questions, on
    one fixed scoring axis. Estimate a question offset on other sessions only.
    Label-independent ablation on existing scores. It consumes both prompts
    and should not be treated as a deployable single-query model.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("expected finite (observations, 2) scores")
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(x):
        raise ValueError("need one session id per row")
    if groups.dtype.kind not in "iuUS" or len(np.unique(groups)) < 2:
        raise ValueError("need two or more integer or text session ids")
    mean = x.mean(axis=1, keepdims=True)
    result = np.empty_like(x)
    for key in np.unique(groups):
        test = groups == key
        offset = (x[~test] - mean[~test]).mean(axis=0)
        result[test] = mean[test] + offset
    return result
