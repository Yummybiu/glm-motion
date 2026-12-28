"""Adaptive GLM multiple-choice scoring with a bound on each unread row.

A row is one prompt with rotated class order. Several rows may share a batch.
Exact agreement applies only to this bounded aggregation on identical row scores.
"""
from dataclasses import dataclass
from math import exp, fsum, isfinite, log

from selective_index import pose_prior


@dataclass(frozen=True)
class Readout:
    label: int
    rows: tuple
    scores: tuple
    margin: float
    remaining: int
    certified: bool


def paired_order(n):
    if type(n) is not int or n < 2:
        raise ValueError("At least two choices needed")
    half = (n + 1) // 2
    return tuple(j for i in range(half) for j in (i, i + half) if j < n)


def canonical(row, offset):
    """Token slot j in this left-rotated prompt stands for class (j+offset) % n."""
    x = tuple(float(a) for a in row)
    n = len(x)
    if (n < 2 or not all(map(isfinite, x)) or type(offset) is not int
            or not 0 <= offset < n):
        raise ValueError("Invalid choice logits or shift")
    return tuple(x[(i - offset) % n] for i in range(n))


def conditional(scores):
    """Normalize over just the permitted answer letters, not over the vocabulary."""
    high = max(scores)
    terms = tuple(exp(x - high) for x in scores)
    total = fsum(terms)
    return tuple(x / total for x in terms)


def decide(neighbours, read_row, classes=6, *, stop=True, order=None, limit=None,
           mode="bounded", fusion=True):
    """Request only the row offsets that are used.

    The bounded path sums letter probabilities, then adds the log pose prior
    once. The mean path instead averages raw letter logits and never certifies
    a proper prefix. A requested fixed prefix can be inconclusive.
    """
    prior = pose_prior(neighbours, classes)
    order = tuple(order) if order is not None else paired_order(classes)
    if (len(order) != classes or any(type(i) is not int for i in order)
            or set(order) != set(range(classes))):
        raise ValueError("Need a complete permutation of offsets")
    if limit is None:
        limit = classes
    if type(limit) is not int or not 1 <= limit <= classes or mode not in ("bounded", "mean"):
        raise ValueError("Invalid readout or row budget")
    base = tuple(log(x) if fusion else 0. for x in prior)
    values = []
    for i, offset in enumerate(order[:limit], 1):
        row = canonical(read_row(offset), offset)
        if len(row) != classes:
            raise ValueError("Row size does not match class count")
        values.append(conditional(row) if mode == "bounded" else row)
        scale = 1. if mode == "bounded" else 1. / i
        scores = tuple(b + fsum(col) * scale for b, col in zip(base, zip(*values)))
        best = max(range(classes), key=scores.__getitem__)
        margin = scores[best] - max(v for j, v in enumerate(scores) if j != best)
        remaining = classes - i
        # Every unread row can shrink a pairwise margin by at most 1.
        cert = remaining == 0 or (mode == "bounded" and margin > remaining + 1e-10)
        if (stop and cert) or i == limit:
            return Readout(best, order[:i], scores, margin, remaining, cert)


def allocate(clips, priority, read_row, budget, classes=6, *, limit=None, mode="bounded",
             stop=True):
    """Spend only when the worst-case cost of the next request is affordable.

    Unverified clips are left to the caller's pose-only fallback. The supplied
    priority order is fixed before any GLM row is read.
    """
    clips = tuple(clips)
    by_key = {c.key: c for c in clips}
    priority = tuple(priority)
    if (len(by_key) != len(clips) or len(set(priority)) != len(priority)
            or not set(priority) <= set(by_key)):
        raise ValueError("Duplicate or unknown clip")
    for c in clips:
        c.validate(classes)
    cap = classes if limit is None else limit
    if (type(cap) is not int or not 1 <= cap <= classes or type(budget) is not int
            or budget < 0 or mode not in ("bounded", "mean")):
        raise ValueError("Invalid allocation")
    out = {}
    for k in priority:
        if budget < cap:
            break
        clip = by_key[k]
        r = decide(clip.neighbours, lambda o: read_row(k, clip.frames, o), classes,
                   stop=stop, limit=cap, mode=mode)
        out[k] = r
        budget -= len(r.rows)
    return out, budget
