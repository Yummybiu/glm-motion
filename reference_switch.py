"""Strict tests for a pair of questions and two candidate positions.

Axes for the factorial test: instance, reference, question, candidate.
The flexible retrieval test accepts zero, one, or two correct positions.
"""
import numpy as np


def _finite(value):
    x = np.asarray(value, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Scores must be finite")
    return x


def _binary(value, shape):
    a = np.asarray(value)
    if a.shape != shape or not np.isin(a, (0, 1)).all():
        raise ValueError("Expected binary values of matching shape")
    return a.astype(bool)


def change_score(reference, candidates):
    """Positive only for opposite signs, limited by the less certain end."""
    a = _finite(reference)
    b = _finite(candidates)
    if b.shape != a.shape + (2,):
        raise ValueError("Expected two candidates per reference score")
    a = a[..., None]
    return np.maximum(np.minimum(a, -b), np.minimum(-a, b))


def factorial(scores, target):
    """Target is the winning slot 0 or 1. A tie never counts as a win."""
    s = _finite(scores)
    if s.ndim != 4 or s.shape[1:] != (2, 2, 2) or not len(s):
        raise ValueError("Expected nonempty [case, reference, question, slot]")
    y = _binary(target, s.shape[:-1])
    if (y[:, 0] == y[:, 1]).any() or (y[:, :, 0] == y[:, :, 1]).any():
        raise ValueError("Changing either reference or question must flip the target")
    margin = (s[..., 0] - s[..., 1]) * np.where(y, -1., 1.)
    ok = margin > 0
    return dict(blocks=len(s), correct=int(ok.sum()), tied=int((margin == 0).sum()),
                by_question=ok.sum((0, 1)).tolist(),
                both_questions=int(ok.all(2).sum()), both_references=int(ok.all(1).sum()),
                all_four=int(ok.all((1, 2)).sum()),
                interaction_positive=int((margin.sum((1, 2)) > 0).sum()))


def retrieve(preview, detail, relevant, *, fallback=False):
    """Select using previews alone. Only the selected detail may authorize a return.

    With fallback=True, exact preview ties go to the first (anonymized) slot.
    The verification gate always requires strictly positive evidence.
    """
    x = _finite(preview)
    if x.ndim != 3 or x.shape[1:] != (2, 2) or len(x) == 0:
        raise ValueError("Expected nonempty [case, question, slot]")
    slot = x.argmax(-1)
    tied = x[..., 0] == x[..., 1]
    d = np.asarray(detail)
    if d.shape != x.shape:
        raise ValueError("Detail shape differs from preview")
    chosen = _finite(np.take_along_axis(d, slot[..., None], -1)[..., 0])
    y = _binary(relevant, x.shape)
    exists = y.any(-1)
    valid = ~tied if not fallback else np.ones_like(tied)
    selected = np.take_along_axis(y, slot[..., None], -1)[..., 0] & valid
    sent = (chosen > 0) & valid
    success = sent & selected
    ok = np.where(exists, success, ~sent)
    split = (y.sum(-1) == 1).all(1) & (y[:, 0, 0] != y[:, 1, 0])

    def counts(mask):
        return dict(n=int(mask.sum()), positive=int((exists & mask).sum()),
                    selected=int((selected & mask).sum()),
                    hit=int((success & mask).sum()),
                    false_return=int((sent & ~exists & mask).sum()),
                    wrong_slot=int((sent & ~selected & exists & mask).sum()),
                    tied=int((tied & mask).sum()), correct=int((ok & mask).sum()))

    return dict(total=counts(np.ones_like(exists)),
                questions=[counts(np.broadcast_to(np.arange(2) == j, exists.shape))
                           for j in range(2)],
                joint=int(ok.all(1).sum()), split=int(split.sum()),
                split_selected=int(selected[split].all(1).sum()),
                split_hit=int(success[split].all(1).sum()))
