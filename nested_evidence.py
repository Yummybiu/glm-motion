"""Evaluate nested yes/no questions without scoring a tie as either an answer or a contradiction.

For example, 'is at least one hand holding a weight?' and 'are both
hands holding a weight?' are nested. Each row uses one photograph.
The allowed labels are zero, one, two and None (unknown). A positive
margin means yes. No images, model weights or network calls are required.
"""
from collections import Counter
from math import isfinite
from numbers import Integral, Real


def _margin(v):
    if isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v):
        raise ValueError("Expected a finite margin")
    return (1 if v > 0 else -1 if v < 0 else 0)


def outcome(any_margin, both_margin):
    """Return a unique count, 'tie' or 'conflict'. The order is not interchangeable."""
    a, b = _margin(any_margin), _margin(both_margin)
    if not a or not b:
        return "tie"
    if a < b:
        return "conflict"
    return int(a > 0) + int(b > 0)


def _rows(truth, margins):
    truth, margins = list(truth), list(margins)
    if len(truth) != len(margins):
        raise ValueError("Expected a pair of margins per item")
    for label, pair in zip(truth, margins):
        if label is not None:
            if isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1, 2):
                raise ValueError("Expected count 0, 1, 2 or None")
            label = int(label)
        a, b = pair
        yield label, outcome(a, b)


def summarize(truth, margins):
    """Keep ties and contradictions in the denominator. Count them separately."""
    matrix = {i: Counter({key: 0 for key in (0, 1, 2, "tie", "conflict")}) for i in range(3)}
    unknown = 0
    for actual, prediction in _rows(truth, margins):
        if actual is None:
            unknown += 1
        else:
            matrix[actual][prediction] += 1
    total = [sum(matrix[c].values()) for c in range(3)]
    hit = [matrix[c][c] for c in range(3)]
    macro = sum(h / n for h, n in zip(hit, total)) / 3 if all(total) else None
    return dict(
        known=sum(total), unknown=unknown, both_correct=sum(hit),
        should_change=total[1], correct_change=hit[1],
        should_agree=total[0]+total[2],
        false_single=matrix[0][1]+matrix[2][1],
        same_conflicts=matrix[0]["conflict"]+matrix[2]["conflict"],
        same_ties=matrix[0]["tie"]+matrix[2]["tie"],
        all_conflicts=sum(r["conflict"] for r in matrix.values()),
        all_ties=sum(r["tie"] for r in matrix.values()),
        totals=total, hits=hit, macro=macro,
        matrix={str(c): {str(k): n for k, n in row.items()} for c, row in matrix.items()},
    )


def compare(truth, baseline, candidate):
    """Count paired rescues and regressions for the same and differing true answers."""
    truth = list(truth)
    old, new = list(_rows(truth, baseline)), list(_rows(truth, candidate))
    table = {k: dict(rescued=0, damaged=0, still_correct=0, still_wrong=0)
             for k in ("should_change", "should_agree")}
    for (label, before), (_, after) in zip(old, new):
        if label is None:
            continue
        key = "should_change" if label == 1 else "should_agree"
        if before == label:
            status = "still_correct" if after == label else "damaged"
        else:
            status = "rescued" if after == label else "still_wrong"
        table[key][status] += 1
    return table
