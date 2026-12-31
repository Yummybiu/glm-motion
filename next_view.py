"""Allocate two new views after inspecting two images of a recording.

The immutable semantic codes are L (only first supported), R (only
second), B (both) and N (neither). The model may instead be prompted
for an action using three codes, mapping L to "search the second".
A decision is never an answer. Verify both claims on paid views.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Receipt:
    evidence: str
    direction: int  # 0 search first, 1 search second, 2 cover both
    reason: str
    scores: tuple[float, ...]


def align(rows):
    """Average option scores by meaning. Require every top token to be legal.

    rows contains (semantic order of letters, logits, legal letter offset).
    The last field is None when the unconstrained vocabulary winner is
    outside the offered letters. Invalid outputs are never silently forced
    to one of the legal answers. Changing image order is separate from
    changing the question order (map L/R back *before* this call).
    """
    rows = list(rows)
    if not rows:
        raise ValueError('no observations')
    codes = {3: 'LRB', 4: 'LRBN'}.get(len(rows[0][0]))
    if codes is None:
        raise ValueError('unknown decision vocabulary')
    observed = []
    legal = True
    for order, logits, winner in rows:
        x = np.asarray(logits, dtype=float)
        if (not isinstance(order, str) or sorted(order) != sorted(codes)
                or x.shape != (len(codes),) or not np.isfinite(x).all()):
            raise ValueError('bad option row')
        if winner is None:
            legal = False
        elif (type(winner) is not int or not 0 <= winner < len(x)
              or x[winner] != x.max()):
            raise ValueError('declared option is not a top token')
        observed.append([x[order.index(c)] for c in codes])
    mean = np.mean(observed, axis=0)
    if not np.isfinite(mean).all():
        raise ValueError('invalid aggregate')
    scores = tuple(map(float, mean))
    if not legal:
        return Receipt('?', 2, 'invalid', scores)
    if np.count_nonzero(mean == mean.max()) != 1:
        return Receipt('?', 2, 'tie', scores)
    code = codes[int(mean.argmax())]
    return Receipt(code, {'L': 1, 'R': 0, 'B': 2, 'N': 2}[code], 'ok', scores)


@dataclass(frozen=True)
class Route:
    paid: tuple[int, ...]
    direction: tuple[int, int]
    focus: tuple[int, int]


def _bounded(a):
    x = np.array(a, dtype=float, copy=True)
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError('expected finite values in [0,1]')
    return x


def plan(prior, similarity, focus, seed, direction, *, tie=None, penalty=.25):
    """Plan two more reads with a shared budget of four, including the seed.

    The caller must compute prior and similarity from a permitted index.
    No visual scores or images on the unread suffix are needed.
    """
    x, sim = _bounded(prior), _bounded(similarity)
    if x.ndim != 2 or x.shape[0] < 4 or sim.shape != (len(x), len(x)):
        raise ValueError('invalid position or redundancy table')
    n, d = x.shape
    focus, seed, direction = tuple(focus), tuple(seed), tuple(direction)
    tie = tuple(range(n) if tie is None else tie)
    for indices, end in [(focus, d), (seed, n), (direction, 3)]:
        if len(indices) != 2 or any(type(i) is not int or not 0 <= i < end for i in indices):
            raise ValueError('invalid pair of targets, positions or directions')
    if (len(set(seed)) != 2 or len(set(focus)) != 2 or
            type(penalty) not in (int, float) or not 0 <= penalty <= 1 or
            any(type(i) is not int for i in tie) or sorted(tie) != list(range(n))):
        raise ValueError('duplicate choices or bad order')
    selected = list(seed)
    for code in direction:
        goals = list(focus) if code == 2 else [focus[code]]
        value = x[:, goals].sum(1) * (1. - penalty * sim[:, selected].max(1))
        value[selected] = -np.inf
        selected.append(int(np.lexsort((tie, -value))[0]))
    return Route(tuple(selected), direction, focus)


def inspect(prior, similarity, focus, seed, observe, decide, **kwargs):
    """Give the decision function only the two targets and the two paid views."""
    focus, seed = tuple(focus), tuple(seed)
    x, sim = _bounded(prior), _bounded(similarity)
    if kwargs.get('tie') is not None:
        kwargs['tie'] = tuple(kwargs['tie'])
    # Validate everything before consuming a single image.
    plan(x, sim, focus, seed, (2, 2), **kwargs)
    if not callable(observe) or not callable(decide):
        raise ValueError('expected observation and decision callbacks')
    prefix = tuple(observe(i) for i in seed)
    receipt = decide(focus, prefix)
    if not isinstance(receipt, Receipt):
        raise ValueError('missing decision receipt')
    route = plan(x, sim, focus, seed, (receipt.direction,) * 2, **kwargs)
    return route, receipt, prefix + tuple(observe(i) for i in route.paid[2:])
