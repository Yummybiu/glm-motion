"""Select two of four source observations with explicit missing-data fallbacks."""

from math import isfinite


def select_pair(values):
    if len(values) != 4 or any(x is not None and not isfinite(x) for x in values):
        raise ValueError("Four finite values or None expected")
    pairs = [
        (i, j) for i in [0, 1] for j in [2, 3] if values[i] is not None and values[j] is not None
    ]
    if not pairs:
        return (0, 3), False
    return max(pairs, key=lambda t: (values[t[0]] - values[t[1]], t[1] - t[0], -t[0])), True


def two_scores(states, pair):
    if len(states) != 4 or len(pair) != 2 or pair[0] not in (0, 1) or pair[1] not in (2, 3):
        raise ValueError("One observation per half required")
    first, last = (states[k] for k in pair)
    if not all(len(p) == 2 and all(isfinite(x) for x in p) for p in (first, last)):
        raise ValueError("Invalid state evidence")
    return min(first[0], last[1]), min(first[1], last[1])


def verify_past(row, target, pts):
    h = row["history"]
    if (
        len(h) != 16
        or not 0 <= target < len(pts)
        or h[0] < 0
        or any(i >= j for i, j in zip(h, h[1:]))
        or h[-1] >= target
        or any(pts[i] >= pts[j] for i, j in zip(h, h[1:]))
        or pts[target] - pts[h[-1]] != row["delta"]
        or not 140000 <= row["delta"] <= 180000
    ):
        raise ValueError("Invalid observation history or prediction horizon")
    return True
