"""Build stable same-query preferences and flag when time alone is predictive.

This is an offline audit. Answer scores and correctness are never online inputs.
Only compare exact same candidate IDs with an explicit chronological order.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import numpy as np


@dataclass(frozen=True)
class Choice:
    clip: str
    query: str
    earlier: int
    later: int
    prefer_earlier: bool


def preferences(clip, query, times, margins):
    """Margins have shape [candidate, fixed-answer-order replay].

    Each value is the logit for the gold option minus the best alternative.
    Require at least two presentations. A tie cannot certify either side.
    """
    if any(not isinstance(k, str) or not k.strip() for k in (clip, query)):
        raise ValueError("Missing clip or query ID")
    a = np.asarray(margins, dtype=float)
    t = tuple(times)
    if (a.ndim != 2 or a.shape[0] != len(t) or min(a.shape) < 2
            or not np.isfinite(a).all() or any(type(x) is not int for x in t)
            or any(i >= j for i, j in zip(t, t[1:]))):
        raise ValueError("Need unique chronological times and finite replay margins")
    good = np.flatnonzero((a > 0).all(1))
    bad = np.flatnonzero((a < 0).all(1))
    return tuple(Choice(clip, query, min(t[i], t[j]), max(t[i], t[j]), t[i] < t[j])
                 for i, j in product(good, bad))


def audit_choices(rows):
    """Return per-clip diagnostics and pairs whose preference reverses with query."""
    by_clip, by_pair = defaultdict(list), defaultdict(dict)
    for row in rows:
        if (not isinstance(row, Choice) or type(row.prefer_earlier) is not bool
                or type(row.earlier) is not int or type(row.later) is not int
                or row.earlier >= row.later or not isinstance(row.clip, str)
                or not isinstance(row.query, str) or not row.clip.strip()
                or not row.query.strip()):
            raise ValueError("Invalid preference")
        pair = by_pair[row.clip, row.earlier, row.later]
        if row.query in pair:
            raise ValueError("Duplicate clip, time pair and question")
        pair[row.query] = row.prefer_earlier
        by_clip[row.clip].append(row.prefer_earlier)
    reversals = {key: dict(value) for key, value in by_pair.items() if len(set(value.values())) == 2}
    counts = {key: (sum(value), len(value) - sum(value)) for key, value in by_clip.items()}
    return counts, reversals
