"""Trace how changes to per-frame scores affect a four-frame video reader.

CPU only. A row is a JSON object with times, baseline, variant and windows.
Each window carries a span and an optional matched flag, for analysis only.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

EPSILON = 1e-8


def choose(times, scores, indices, midpoint):
    """Pick the highest score or fall back to the nearest available timestamp."""
    if len(indices) >= 2 and np.ptp(scores[indices]) >= EPSILON:
        return int(indices[np.argmax(scores[indices])])
    right = min(int(np.searchsorted(times, midpoint)), len(times) - 1)
    if right and midpoint - times[right - 1] <= times[right] - midpoint:
        return right - 1
    return right


def replay(times, baseline, variant, span):
    """Inspect the actual winner and a sufficient condition for stability."""
    t, a, b = (np.asarray(x, dtype=float) for x in (times, baseline, variant))
    if (t.ndim != 1 or len(t) == 0 or a.shape != t.shape or b.shape != t.shape
            or not np.isfinite([t, a, b]).all() or not np.all(np.diff(t) > 0)):
        raise ValueError("Expected matching finite vectors and increasing times")
    left, right = span
    if not np.isfinite([left, right]).all() or left >= right or left < t[0] or right > t[-1]:
        raise ValueError("Window must have positive width and fit in the timeline")
    edges = np.linspace(left, right, 5)
    slots = []
    for x, y in zip(edges, edges[1:]):
        ids = np.flatnonzero((t >= x) & (t < y))
        old = choose(t, a, ids, (x + y) / 2)
        new = choose(t, b, ids, (x + y) / 2)
        available = len(ids) >= 2
        gap = delta = 0.
        if available:
            ordered = np.sort(a[ids])
            gap = float(ordered[-1] - ordered[-2])
            delta = float(np.max(abs(b[ids] - a[ids])))
        perturbed = available and delta > EPSILON
        stable = bool(perturbed and gap > 2 * delta and np.ptp(b[ids]) >= EPSILON)
        if stable and old != new:
            raise ArithmeticError("A guaranteed winner changed")
        slots.append(dict(before=old, after=new, available=available,
                          perturbed=perturbed, gap=gap, max_change=delta,
                          guaranteed=stable, changed=old != new))
    return slots


def summarize(records):
    """Count windows separately from sampling slots, with optional temporal labels."""
    counts = {}
    for row in records:
        for window in row["windows"]:
            flag = window.get("matched")
            if flag is not None and type(flag) is not bool:
                raise ValueError("matched must be boolean or omitted")
            group = {True: "matched", False: "other", None: "unknown"}[flag]
            slots = replay(row["times"], row["baseline"], row["variant"], window["span"])
            dest = counts.setdefault(group, Counter())
            dest.update(windows=1, changed_windows=int(any(s["changed"] for s in slots)))
            for slot in slots:
                dest.update(slots=1, **{k: int(slot[k]) for k in
                                       ("available", "perturbed", "guaranteed", "changed")})
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    args = parser.parse_args()
    with args.jsonl.open(encoding="utf-8") as stream:
        print(json.dumps(summarize(json.loads(line) for line in stream if line.strip()), indent=2))
