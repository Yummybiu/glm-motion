"""Independent observations and ordered retrieval. No timestamps, camera or scene labels."""

from math import isfinite


def undo_positions(rows):
    """Each successive prompt rotates the meanings of the options by one step left."""
    n = len(rows)
    if n < 2 or any(len(r) != n or not all(isfinite(x) for x in r) for r in rows):
        raise ValueError("One finite row per cyclic ordering required")
    return tuple(sum(rows[r][(j - r) % n] for r in range(n)) / n for j in range(n))


def contact_margins(values, use_unknown=True):
    """Signed evidence for observed contact and separation from three candidate logits."""
    if len(values) != 3 or not all(isfinite(x) for x in values):
        raise ValueError("Contact, separated and unknown logits required")
    c, f, u = values
    if use_unknown:
        return c - max(f, u), f - max(c, u)
    return c - f, f - c


def directed_scores(states, centered=False):
    """Best ordered contact -> separation witness and weakest separated observation.

    Each state is (contact, separated) for one of four frames, or None if unmeasurable.
    Missing states penalize sustained separation and do not witness a transition.
    """
    if len(states) != 4 or any(
        x is not None and (len(x) != 2 or not all(isfinite(t) for t in x)) for x in states
    ):
        raise ValueError("Four finite pairs or missing observations required")
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4) if not centered or (i, j) == (1, 2)]
    contact = max(
        (
            min(states[i][0], states[j][1])
            for i, j in pairs
            if states[i] is not None and states[j] is not None
        ),
        default=-1e6,
    )
    separated = min((v[1] if v is not None else -1e6) for v in states)
    return contact, separated


def frame_interventions(states):
    if len(states) != 4:
        raise ValueError("Four observations required")
    return {"normal": list(states), "reverse": list(reversed(states)), "still": [states[1]] * 4}
