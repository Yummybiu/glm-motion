"""Matched selector replay on a 4+2 frame budget. No forecasting model is required.

Supply one precomputed scalar per target frame, or None if it is not observable
from the allowed history. This module only evaluates how those scores affect
the choice of an interval. References do not enter selection or ranking.
"""
from math import isfinite

from proposal_audit import reread
from transfer_replay import best_gap, combine, contact_drop, evidence


def gap_peaks(values):
    """The three open-left, closed-right intervals of a 28-frame window."""
    if len(values) != 28 or any(x is not None and not isfinite(x) for x in values):
        raise ValueError("Expected 28 finite values or missing entries")
    return [
        max((x for x in values[i + 1:i + 10] if x is not None), default=None)
        for i in (0, 9, 18)
    ]


def run(values, read, fuse=False):
    """Rank one clip. Only the four initial observations enter the selector."""
    n = len(values)
    if n < 28:
        raise ValueError("Shorter than one window")
    starts = sorted(set(range(0, n - 27, 9)) | {n - 28})
    cache = {}

    def lookup(i):
        if i not in cache:
            cache[i] = tuple(read(i))
        return cache[i]

    rows = []
    for start in starts:
        peaks = gap_peaks(values[start:start + 28])

        def choose(initial):
            return best_gap(combine(contact_drop(initial), peaks) if fuse else peaks)

        frames = [start + t for t in (0, 9, 18, 27)]
        row = reread(frames, lookup, choose)
        rows.append(dict(start=start, peaks=peaks, **row))
    return dict(windows=rows, winner=max(rows, key=lambda r: r["score"]),
                unique=len(cache), reads=6 * len(rows))


def compare(before, after, reference):
    """Check the chain from gap scores to changes in final localization."""
    a, b = before["windows"], after["windows"]
    if not a or [r["start"] for r in a] != [r["start"] for r in b]:
        raise ValueError("Compare the same nonempty set of candidate windows")
    left, right = reference
    changes = []
    for x, y in zip(a, b):
        vx, vy = x["peaks"], y["peaks"]
        valid = [i for i, v in enumerate(vx) if v is not None]
        if valid != [i for i, v in enumerate(vy) if v is not None]:
            raise ValueError("Missingness changed between the two methods")
        t = x["start"]
        possible = any(t + j <= left and t + j + 3 >= right for j in range(0, 27, 3))
        selected = x["selected"] != y["selected"]
        if selected != (x["frames"] != y["frames"]):
            raise ValueError("Selection and observations disagree")
        changes.append(dict(
            start=t, eligible=len(valid), possible=possible,
            perturbed=any(abs(vx[i] - vy[i]) > 1e-6 for i in valid),
            selected=selected, pair=x["pair"] != y["pair"],
            score=abs(x["score"] - y["score"]) > 1e-6,
            before=evidence(x["pair"], reference)["bracket"],
            after=evidence(y["pair"], reference)["bracket"],
        ))
    p, q = before["winner"]["pair"], after["winner"]["pair"]
    return dict(changes=changes, pair_changed=p != q,
                window_changed=before["winner"]["start"] != after["winner"]["start"],
                before=evidence(p, reference), after=evidence(q, reference))


def choices(states):
    """Post-hoc only. Enumerate all three possible 4+2 observations at every start."""
    n = len(states)
    if n < 28:
        raise ValueError("Shorter than one window")
    grid = []
    for start in sorted(set(range(0, n - 27, 9)) | {n - 28}):
        base = [start + 9 * j for j in range(4)]
        grid.append([reread(base, states.__getitem__, lambda _, j=j: j) for j in range(3)])
    return grid


def ceiling(grid, reference):
    """Exact upper bounds when each window can pick any one of its three actions.

    For a given correct candidate to win globally, every other window must have
    at least one action ranked below that candidate. Equal scores prefer the
    earliest start. This is an oracle using references and all alternate reads.
    """
    if not grid or any(len(group) != 3 for group in grid):
        raise ValueError("Expected three actions at each window")
    floors = [min(w["score"] for w in group) for group in grid]
    first = max(range(len(grid)), key=lambda i: (floors[i], -i))
    second = max(((v, -i) for i, v in enumerate(floors) if i != first), default=None)
    can_read = can_decode = can_win = False
    for i, group in enumerate(grid):
        other = second if i == first else (floors[first], -first)
        for w in group:
            ix = w["frames"]
            if any(evidence((a, b), reference)["bracket"] for a, b in zip(ix, ix[1:])):
                can_read = True
            if evidence(w["pair"], reference)["bracket"]:
                can_decode = True
                if other is None or (w["score"], -i) > other:
                    can_win = True
    return dict(can_read=can_read, can_decode=can_decode, can_win=can_win)
