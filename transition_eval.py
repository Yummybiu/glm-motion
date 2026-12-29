"""One-to-one evaluation of directional events on a fixed observation grid.

A reference (start, end, direction) bounds a transition using two observations.
A proposal (time, direction, score) is the output of a retrieval system.
Time units (frames, seconds, or grid indices) must match.
"""
from math import isfinite
from numbers import Real


def _num(x):
    if isinstance(x, (bool, str)) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("Expected a finite real number")
    return float(x)


def _direction(x):
    if _num(x) not in (-1, 1):
        raise ValueError("A direction must be -1 or 1")
    return int(x)


def brackets(times, states, max_span):
    """Find reference intervals and explicitly return all uncertain spans.

    Values +1 and -1 denote observable states. 0 denotes an unknown state.
    A long gap is never used to infer a single change or a confirmed absence.
    """
    t = [_num(a) for a in times]
    y = [_num(a) for a in states]
    d = _num(max_span)
    if len(t) != len(y) or not t or d <= 0 or any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError("Expected a nonempty increasing clock and a positive span")
    if not set(y) <= {-1, 0, 1}:
        raise ValueError("Unknown state code")
    valid = [i for i, v in enumerate(y) if v]
    if not valid:
        return [], [(t[0], t[-1])]
    events = []
    gaps = [(t[0], t[valid[0]])] if valid[0] else []
    for i, j in zip(valid, valid[1:]):
        if t[j] - t[i] > d:
            gaps.append((t[i], t[j]))
        elif y[i] != y[j]:
            events.append((t[i], t[j], int(y[j])))
        elif i + 1 < j:
            gaps.append((t[i], t[j]))
    if valid[-1] < len(t) - 1:
        gaps.append((t[valid[-1]], t[-1]))
    return events, gaps


def _one_direction(refs, pred, tolerance):
    """Maximize cardinality, then minimize summed point-to-interval distance.

    For disjoint intervals in time order and sorted point predictions, an optimal
    noncrossing matching exists. The dynamic program deliberately ignores scores.
    """
    rr = sorted(refs)
    pp = sorted(pred)
    if any(b[0] < a[1] for a, b in zip(rr, rr[1:])):
        raise ValueError("Overlapping same-direction references are ambiguous")
    # Each cell holds (negative match count, error, original index pairs).
    prev = [(0, 0., ())] * (len(pp) + 1)
    for start, end, r in rr:
        row = [prev[0]]
        for j, (point, p) in enumerate(pp, 1):
            val = min(prev[j], row[-1])
            distance = max(0., start - point, point - end)
            if distance <= tolerance:
                n, d, pairs = prev[j - 1]
                val = min(val, (n - 1, d + distance, pairs + ((r, p),)))
            row.append(val)
        prev = row
    return prev[-1]


def match(references, predictions, tolerance=0.):
    """Return disjoint matches using original indices and raw counts.

    No proposal is discarded here. For a sensitivity run excluding unknown
    intervals, filter the predictions explicitly before calling this function.
    """
    tol = _num(tolerance)
    if tol < 0:
        raise ValueError("Negative tolerance")
    refs, pred = {-1: [], 1: []}, {-1: [], 1: []}
    for i, (a, b, sign) in enumerate(references):
        a, b = _num(a), _num(b)
        if b <= a:
            raise ValueError("Invalid time interval")
        refs[_direction(sign)].append((a, b, i))
    for i, (t, sign, score) in enumerate(predictions):
        _num(score)
        pred[_direction(sign)].append((_num(t), i))
    pairs, error = [], 0.
    for side in (-1, 1):
        _, cost, indices = _one_direction(refs[side], pred[side], tol)
        pairs.extend(indices)
        error += cost
    n = len(pairs)
    return dict(matches=sorted(pairs), hit=n, extra=sum(map(len, pred.values())) - n,
                missed=sum(map(len, refs.values())) - n, error=error)
