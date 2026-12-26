"""Frozen three-slot replay policies, without access to target frames or scores."""
from statistics import median
from math import isfinite


def _triple(values):
    result = tuple(values)
    if len(result) != 3 or not all(map(isfinite, result)):
        raise ValueError("Three finite values required")
    return result


def shift(current, history, threshold=0.05):
    """Earlier, unchanged, or later based on normalized prefix hip descent.

    Measurements are rounded to 1e-4 of a torso. The threshold is an
    exploratory constant, not an estimate of a subject's true speed.
    """
    if not isfinite(current) or not isfinite(threshold) or round(threshold * 10000) <= 0:
        raise ValueError("Invalid observation or threshold")
    previous = median(round(v * 10000) for v in _triple(history))
    delta = round(current * 10000) - previous
    limit = round(threshold * 10000)
    return int(delta <= -limit) - int(delta >= limit)


def plan(slots, displacement=0):
    """Return a time per requested phase. Never clip against the actual video end."""
    slots = _triple(slots)
    if not slots[0] < slots[1] < slots[2] or displacement not in (-1, 0, 1):
        raise ValueError("Increasing times and a one-slot shift required")
    return tuple(slots[max(0, min(2, j + displacement))] for j in range(3))


def gated_shift(delta_units, original, swapped):
    """Two binary scores decide whether to move. The sign comes from the program.

    Score x = abs(delta_units) and y = 499, then swap the numbers, keeping
    A = x <= y and B = x > y. One unit is 1e-4 of the torso length.
    """
    from evidence_pairs import fixed_order_contrast
    if type(delta_units) is not int:
        raise ValueError("Expected signed integer units")
    move = fixed_order_contrast(original, swapped)
    return (int(delta_units < 0) - int(delta_units > 0)) * move


def conditional_scores(logits, phase):
    """Subtract scores for other queries, in the same fixed option order.

    Each row gives logits over the same three slots for one question.
    Three rows cost three forward examples. No future observations are used.
    """
    matrix = tuple(_triple(row) for row in logits)
    if len(matrix) != 3 or phase not in (0, 1, 2):
        raise ValueError("Expected three questions and an index")
    return tuple(matrix[phase][s] - 0.5 * sum(matrix[j][s] for j in range(3) if j != phase)
                 for s in range(3))


def account(reference, proposal, valid_slots):
    """Count net gains over all queries, including uncovered and regressed ones."""
    if not reference or reference.keys() != proposal.keys() or reference.keys() != valid_slots.keys():
        raise ValueError("Expected identical nonempty question keys")
    totals = dict(missed=0, rescued=0, lost=0, uncovered=0, original=0, selected=0)
    for key, slot in reference.items():
        other = proposal[key]
        possible = set(valid_slots[key])
        if not (possible | {slot, other}) <= {0, 1, 2}:
            raise ValueError("Invalid candidate index")
        before, after = slot in possible, other in possible
        totals["original"] += before
        totals["selected"] += after
        totals["uncovered"] += not possible
        totals["missed"] += bool(possible) and not before
        totals["rescued"] += not before and after
        totals["lost"] += before and not after
    return totals
