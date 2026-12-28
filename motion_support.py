"""Build a cross-session motion index using a limited number of GLM reads.

Only poses and session IDs are used for coverage. The optional second stage
receives the selected support clips' GLM scores, never unseen clip labels.
No learned parameters or class-balanced sampling. Scores are not calibrated.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from rotation_reader import canonical, conditional


def distances(poses, sessions):
    """Minimum squared distance per query frame to each other-session clip.

    Inputs are 3 normalized frames, 12 joints in left/right pairs, x and y.
    Matching is independent per frame and may reuse a support frame.
    """
    x = np.asarray(poses, dtype=np.float64)
    groups = np.asarray(sessions)
    if (x.ndim != 4 or x.shape[1:] != (3, 12, 2) or len(x) == 0
            or groups.shape != (len(x),) or not np.isfinite(x).all()):
        raise ValueError("Invalid pose index")
    if any(not isinstance(s, str) or not s for s in sessions):
        raise ValueError("Missing session ID")
    mirror = x.reshape(-1, 3, 6, 2, 2)[:, :, :, ::-1, :].reshape(x.shape).copy()
    mirror[..., 0] *= -1.
    result = np.empty((len(x), 3, len(x)), dtype=np.float64)
    for i, frames in enumerate(x):
        def closest(bank):
            diff = frames[None, :, None] - bank[:, None]
            return np.square(diff).sum((-2, -1)).min(2).T
        result[i] = np.minimum(closest(x), closest(mirror))
        result[i, :, groups == groups[i]] = np.inf
    return result


def _valid(d):
    d = np.asarray(d, dtype=np.float64)
    if (d.ndim != 3 or d.shape[1] != 3 or not d.size or np.isnan(d).any()
            or (d < 0).any()):
        raise ValueError("Require a nonnegative frame-to-support distance tensor")
    return d


def coverage_matrix(d, scale_rank=5):
    d = _valid(d)
    if type(scale_rank) is not int or not 1 <= scale_rank <= d.shape[2]:
        raise ValueError("Invalid scale rank")
    a = d.reshape(-1, d.shape[2])
    scales = np.partition(a, scale_rank - 1, axis=1)[:, scale_rank - 1]
    if not np.isfinite(scales).all():
        raise ValueError("Insufficient other-session clips")
    return np.exp(-a / np.maximum(1e-12, scales[:, None]))


def greedy(affinity, count, prefix=(), weights=None):
    """Maximize weighted sum of best-covered frames; stable tie by input order."""
    a = np.asarray(affinity, dtype=float)
    picked = list(prefix)
    if (a.ndim != 2 or not a.size or not np.isfinite(a).all() or (a < 0).any()
            or type(count) is not int or not len(picked) <= count <= a.shape[1]
            or len(set(picked)) != len(picked)
            or any(type(x) is not int or not 0 <= x < a.shape[1] for x in picked)):
        raise ValueError("Invalid coverage plan")
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    if (w.shape != (len(a),) or not np.isfinite(w).all() or np.any(w < 0)
            or not np.any(w > 0)):
        raise ValueError("Invalid frame weights")
    best = a[:, picked].max(1) if picked else np.zeros(len(a))
    for _ in range(count - len(picked)):
        benefit = np.maximum(a - best[:, None], 0.)
        gains = (benefit * w[:, None]).sum(0)
        gains[picked] = -np.inf
        j = int(np.argmax(gains))
        picked.append(j)
        best = np.maximum(best, a[:, j])
    return tuple(picked)


def transfer(d, beliefs, k=3):
    """Return clip distributions and the actual k source columns per frame."""
    d = _valid(d)
    p = np.asarray(beliefs, dtype=np.float64)
    if (p.ndim != 2 or len(p) != d.shape[2] or p.shape[1] < 2
            or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(1), 1., rtol=0., atol=1e-7)
            or type(k) is not int or not 1 <= k <= d.shape[2]):
        raise ValueError("Invalid support beliefs or neighbour count")
    idx = np.argsort(d, axis=2, kind="stable")[:, :, :k]
    if not np.isfinite(np.take_along_axis(d, idx, axis=2)).all():
        raise ValueError("Insufficient cross-session support, answer unknown")
    return p[idx].mean((1, 2)), idx


def uncertainty_weights(distributions):
    p = np.asarray(distributions, dtype=float)
    if (p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(1), 1., rtol=0., atol=1e-7)):
        raise ValueError("Invalid distributions")
    top = np.sort(p, axis=1)[:, -2:]
    return np.repeat(2. - (top[:, 1] - top[:, 0]), 3)


def visual_support(read_row, offsets=(0, 3), classes=6):
    """Normalize mean GLM letter logits after undoing the choice rotations."""
    offsets = tuple(offsets)
    if (type(classes) is not int or classes < 2 or not offsets
            or len(set(offsets)) != len(offsets)
            or any(type(j) is not int or not 0 <= j < classes for j in offsets)):
        raise ValueError("Invalid GLM offsets")
    rows = [canonical(read_row(o), o) for o in offsets]
    if any(len(r) != classes for r in rows):
        raise ValueError("Wrong vocabulary")
    avg = tuple(sum(col) / len(rows) for col in zip(*rows))
    if not all(map(isfinite, avg)):
        raise ValueError("Invalid GLM logits")
    return conditional(avg)


@dataclass(frozen=True)
class Supports:
    chosen: tuple
    beliefs: tuple
    first: tuple
    offsets: tuple


def acquire(bank, read_row, count, *, first=0, offsets=(0, 3), classes=6,
            feedback_shift=0):
    """Read count distinct clips. Callback receives (bank column, offset).

    Pass only the support pool on both axes. For a feedback ablation, cyclically
    mismatch the initial scores *only while scheduling* the remaining reads.
    """
    bank = _valid(bank)
    offsets = tuple(offsets)
    if (bank.shape[0] != bank.shape[2] or type(first) is not int
            or type(count) is not int or not 0 <= first < count <= len(bank)
            or type(feedback_shift) is not int or (not first and feedback_shift)):
        raise ValueError("Invalid two-stage acquisition")
    a = coverage_matrix(bank)
    prefix = greedy(a, first)
    seen = {}

    def observe(j):
        if j not in seen:
            seen[j] = visual_support(lambda o: read_row(j, o), offsets, classes)
        return seen[j]

    weights = None
    if first:
        p = [observe(j) for j in prefix]
        permuted = np.roll(p, feedback_shift, axis=0)
        distributions, _ = transfer(bank[:, :, list(prefix)], permuted)
        weights = uncertainty_weights(distributions)
    selected = greedy(a, count, prefix, weights)
    return Supports(selected, tuple(observe(j) for j in selected), prefix, offsets)
