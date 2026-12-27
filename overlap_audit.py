"""Can two overlapping queries retrieve the same original pair of repetitions?

Each input covers exactly four consecutive repetitions, A through D. Each
reader sees triples ABC and BCD separately. Pass in shared observations only
after checking that the samples for B and C are identical in both contexts.
This module neither selects frames nor runs a model.
"""
from itertools import product

from sequence_metrics import assess


def _first(edges):
    return next((i for i, flag in enumerate(edges) if flag), 2)


# If AB matches, a first-place answer for ABC says nothing about BC.
CONSISTENT = frozenset(
    (_first(flags[:2]), _first(flags[1:]))
    for flags in product((False, True), repeat=3)
)


def _positions(answers):
    positions = tuple(answers)
    if len(positions) != 2 or any(type(p) is not int or p not in (0, 1, 2)
                                  for p in positions):
        raise ValueError("Use two positions, with 0 first, 1 second, 2 absent")
    return positions


def source_pairs(clips, answers):
    """Translate local positions to ordered source IDs. Absence maps to ()."""
    keys = tuple(clips)
    if len(keys) != 4 or None in keys or len(set(keys)) != 4:
        raise ValueError("Need four distinct source identifiers")
    return tuple(() if slot == 2 else keys[start + slot:start + slot + 2]
                 for start, slot in enumerate(_positions(answers)))


def audit_overlap(clips, center, observed, inside, direction, answers, gap=80):
    """Score two fixed responses against independent quantized reference data.

    center and observed are reference states at phase centers and at actual
    sampling instants, respectively. Never supply a reader's own measurements
    as the reference. None marks missing samples. An out-of-window observation
    cannot support that part of an answer. Clips must come from one group and
    the observations must all refer to the same requested phase.
    """
    ids = tuple(clips)
    picks = _positions(answers)
    states, seen, hits = tuple(center), tuple(observed), tuple(inside)
    if len(states) != 4 or len(seen) != 4 or len(hits) != 4:
        raise ValueError("Need four consecutive repetitions")
    if any(type(x) is not int for x in states):
        raise ValueError("Reference centers must be quantized integers")
    if any(x is not None and type(x) is not int for x in seen):
        raise ValueError("Observed references must be integers or None")
    if any(type(x) is not bool for x in hits):
        raise ValueError("Window flags must be booleans")
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError("Use +1 or -1 for the requested direction")
    if type(gap) is not int or gap < 1:
        raise ValueError("Expected a positive integer threshold")

    predicted = source_pairs(ids, picks)
    checks = [assess(states[i:i + 3], seen[i:i + 3], hits[i:i + 3],
                     direction, picks[i], gap) for i in (0, 1)]
    gold = tuple(r["gold"] for r in checks)
    target = source_pairs(ids, gold)
    if target[0] and target[0] == target[1]:
        kind = "shared"
    elif not any(target):
        kind = "reject"
    elif not all(target):
        kind = "one"
    else:
        kind = "different"
    return dict(kind=kind, target=target, predicted=predicted,
                conflict=int(picks not in CONSISTENT),
                possible=int(all(r["supported"] for r in checks)),
                answer=int(target == predicted),
                left=checks[0]["joint"], right=checks[1]["joint"],
                joint=int(all(r["joint"] for r in checks)))


def aggregate(results):
    """Count overlap pairs; never count an overlapping window as a new video."""
    rows = list(results)
    left = sum(x["left"] for x in rows)
    right = sum(x["right"] for x in rows)
    both = sum(x["joint"] for x in rows)
    return dict(n=len(rows), possible=sum(r["possible"] for r in rows),
                answer=sum(r["answer"] for r in rows), joint=both,
                only_left=left - both, only_right=right - both,
                neither=len(rows) - left - right + both,
                conflict=sum(r["conflict"] for r in rows))
