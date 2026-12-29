"""Score independent yes/no predicates on the same images and on matched images.

Order is meaningful. A strictly positive margin means true. A zero
margin is unresolved. Evaluation does not assume that the two predicates
are mutually exclusive or that one entails the other.
"""
from collections import Counter
from math import isfinite
from numbers import Real, Integral


def _sign(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("Expected a finite scalar margin")
    return "+" if x > 0 else "-" if x < 0 else "?"


def _row(row):
    a, b = row
    return _sign(a) + _sign(b)


def _records(labels, margins):
    labels = list(labels)
    values = [_row(x) for x in margins]
    if len(labels) != len(values):
        raise ValueError("Labels and predictions must refer to the same rows")
    for name in labels:
        if name is not None and name not in ("--", "-+", "+-", "++"):
            raise ValueError("Use a pair of signs, or None for an unknown reference")
    return labels, values


def joint(labels, margins):
    """Report both-correct counts for every reference, including absent cells."""
    labels, values = _records(labels, margins)
    total, hit, tie = Counter(), Counter(), Counter()
    for y, v in zip(labels, values):
        if y is not None:
            total[y] += 1
            hit[y] += int(v == y)
            tie[y] += int("?" in v)
    return dict(
        n=sum(total.values()),
        unresolved=sum(tie.values()),
        unknown=labels.count(None),
        correct=sum(hit.values()),
        cells={k: dict(n=total[k], correct=hit[k], unresolved=tie[k])
               for k in ("--", "-+", "+-", "++")},
    )


def matched(labels, margins, groups):
    """Check every sign along a matched group. Do not allow row reuse.

    A group needs at least two distinct images. The first is the anchor.
    The other references must each differ on just one predicate from it.
    The per-edge totals count exact endpoints, not merely sign changes.
    """
    labels, values = _records(labels, margins)
    edges = {k: dict(n=0, change_correct=0, stable_correct=0, both=0) for k in (0, 1)}
    n = correct = unresolved = 0
    used = set()
    for group in groups:
        group = list(group)
        if len(group) < 2:
            raise ValueError("Expected anchor and at least one counterpart")
        for i in group:
            if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(labels):
                raise ValueError("Invalid row index")
            if i in used or labels[i] is None:
                raise ValueError("Each matched row must be distinct and known")
            used.add(i)
        anchor = group[0]
        for i in group[1:]:
            changed = [q for q in (0, 1) if labels[anchor][q] != labels[i][q]]
            if len(changed) != 1:
                raise ValueError("Exactly one reference must change per edge")
            q = changed[0]
            dst = edges[q]
            moved, held = [all(values[r][j] == labels[r][j] for r in (anchor, i))
                           for j in (q, 1 - q)]
            dst["n"] += 1
            dst["change_correct"] += int(moved)
            dst["stable_correct"] += int(held)
            dst["both"] += int(moved and held)
        n += 1
        correct += int(all(values[r] == labels[r] for r in group))
        unresolved += int(any("?" in values[r] for r in group))
    return dict(n=n, correct=correct, unresolved=unresolved, by_changed_predicate=edges)
