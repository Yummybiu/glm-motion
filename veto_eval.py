"""Accounting for the matched-frame controls. Data-free, accepts unpacked scores."""

from math import isfinite
from temporal_veto import threshold


def equal_grid(n):
    if not isinstance(n, int) or n < 6:
        raise ValueError("A clip needs at least six frames")
    return [round(i * (n - 1) / 5) for i in range(6)]


def aligned_windows(left, right, n):
    if not all(type(x) is int for x in (left, right, n)) or not 5 <= left < right < n:
        raise ValueError("Need contact and separation after a visible lead-in")
    stride = min(3, left // 5)
    if right + stride * 5 >= n:
        raise ValueError("Insufficient follow-through")
    pre = [left - (5 - i) * stride for i in range(6)]
    post = [right + i * stride for i in range(6)]
    return pre, pre[:3] + post[3:], post


def compare(first, second):
    """How often does the first score strictly beat the paired control?"""
    if (
        not first
        or len(first) != len(second)
        or not all(isfinite(x) for v in (first, second) for x in v)
    ):
        raise ValueError("Paired finite lists required")
    return [
        sum(u > v for u, v in zip(first, second)),
        sum(u < v for u, v in zip(first, second)),
        sum(u == v for u, v in zip(first, second)),
    ]


def paired(truth, base, next_policy):
    """Report both directions. Unknown/no recommendation is False, also for positives."""
    if not truth or any(
        len(a) != len(truth) or any(type(x) is not bool for x in a)
        for a in (truth, base, next_policy)
    ):
        raise ValueError("Aligned boolean vectors only")
    out = {}
    for evidence, label in [(True, "tp"), (False, "fp")]:
        pairs = [(a, b) for t, a, b in zip(truth, base, next_policy) if t == evidence]
        out[label] = dict(
            n=len(pairs),
            baseline=sum(a for a, b in pairs),
            recommended=sum(b for a, b in pairs),
            added=sum(b and not a for a, b in pairs),
            removed=sum(a and not b for a, b in pairs),
        )
    return out


def at_recall(positive, negative, recall):
    """In-sample ranking summary only. Always report actual TP with ties included."""
    if not negative or not all(isfinite(v) for v in negative):
        raise ValueError("Negative scores required")
    cut = threshold(positive, recall)
    return dict(
        threshold=cut, tp=sum(x >= cut for x in positive), fp=sum(x >= cut for x in negative)
    )


def rank_auc(positive, negative):
    if (
        not positive
        or not negative
        or not all(isfinite(x) for s in (positive, negative) for x in s)
    ):
        raise ValueError("Two finite classes required")
    return sum((a > b) + 0.5 * (a == b) for a in positive for b in negative) / (
        len(positive) * len(negative)
    )
