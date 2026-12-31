"""Choose and rank at most four contact views for one or two questions.

Receipts are ordered (forehead/hair, mouth/jaw, eye/nose/cheek,
ear/temple) relative to 'no clear contact'. A controller sees only
the ordered candidates, motion estimates and *paid* receipts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable

import numpy as np

from evidence_acquisition import with_none
from region_session import AREAS, fine_request
from target_revisit import affinity, proximity, opportunity, revisit


@dataclass(frozen=True)
class Prior:
    score: np.ndarray
    diverse: np.ndarray
    local: np.ndarray
    initial: np.ndarray
    tie: tuple[int, ...]

    def validate(self):
        n = len(self.tie)
        if (not n or any(type(i) is not int for i in self.tie)
                or sorted(self.tie) != list(range(n))):
            raise ValueError('bad candidate order')
        for a, shape in ((self.score, (n, 4)), (self.diverse, (n, n)),
                         (self.local, (n, n)), (self.initial, (n,))):
            if (not isinstance(a, np.ndarray) or a.shape != shape
                    or a.dtype.kind not in 'ufi' or not np.isfinite(a).all()
                    or (a < 0.).any() or (a > 1.).any()):
                raise ValueError('invalid opportunities or geometry')


def geometry(centre, estimates, seconds, *, tie=None, unknown=()):
    """Build the prior. centre and each estimate have shape [N,17,2].

    Coordinates use COCO-17 ordering and a 640 by 360 working image.
    'centre' is the midpoint between the last observation and linear
    extrapolation. Estimates must be constructed without target pixels.
    Do not substitute zeros for an unobserved pose. Pass that row index
    in unknown (the finite placeholder will have no influence).
    """
    distance, side, features = proximity(centre)
    n = len(distance)
    estimates = list(estimates)
    if not estimates:
        raise ValueError('missing forecast')
    distances = np.stack([proximity(x)[0] for x in estimates], 1)
    p = opportunity(distances)
    diverse, local = affinity(side, features, seconds)
    start = np.exp(-distance.min(1)/.35)
    for i in unknown:
        if type(i) is not int or not 0 <= i < n:
            raise ValueError('bad missing position')
        p[i] = start[i] = 0.
        for mat in (local, diverse):
            mat[i, :] = mat[:, i] = 0.
            mat[i, i] = 1.
    v = Prior(p, diverse, local, start, tuple(range(n) if tie is None else tie))
    v.validate()
    return v


def question_ids(questions):
    """Only unconditional searches are accepted. Never drop a follow-up constraint."""
    codes = []
    for q in questions:
        request = fine_request(q)
        if request is None or request[0] != 'search':
            raise ValueError('expected a supported region search')
        codes.append(request[1])
    if len(codes) not in (1, 2) or len(set(codes)) != len(codes):
        raise ValueError('expected one or two different questions')
    return tuple(codes)


def seeds(prior, count):
    """The first two positions are shared by all controlled interventions."""
    prior.validate()
    if type(count) is not int or not 0 <= count <= len(prior.tie):
        raise ValueError('bad seed count')
    seen = []
    for _ in range(count):
        u = prior.initial.copy().astype(float)
        if seen:
            u -= .25 * prior.diverse[:, seen].max(1)
        u[seen] = -np.inf
        seen.append(int(np.lexsort((prior.tie, -u))[0]))
    return tuple(seen)


def _values(row):
    if row is None:
        return None
    data = np.asarray(row, dtype=float)
    if data.shape != (4,) or not np.isfinite(data).all():
        raise ValueError('expected four finite margins, or None')
    return tuple(map(float, data))


def locate(receipts, goal, *, minimum=0.):
    """Keep the raw forced rank, and separately decide whether to offer it."""
    if (goal not in AREAS or type(minimum) not in (float, int)
            or not math.isfinite(minimum) or minimum < 0):
        raise ValueError('invalid target or threshold')
    j = tuple(AREAS).index(goal)
    usable = [(i, _values(row)) for i, row in receipts.items() if row is not None]
    if not usable:
        return dict(position=None, issued=False, reason='no_view')
    best = max(row[j] for _,row in usable)
    tied = [(i,row) for i,row in usable if row[j] == best]
    if len(tied) != 1:
        return dict(position=None, issued=False, reason='tie')
    i, row = tied[0]
    better = best > max(0., *row[:j], *row[j+1:])
    ok = better and best >= minimum
    return dict(position=i, issued=ok, margin=best,
                reason=('candidate' if ok else 'below_cutoff' if better else 'other_or_no_contact'))


def search(prior: Prior, codes, read: Callable, *, budget=4, feedback='local', minimum=0.):
    """Run one query, or two queries with a *shared* four-view budget.

    'read' accepts a candidate index and returns the raw four signed margins
    or None. Missing crops still occupy one slot. Delayed and fixed modes
    isolate the value of the decisions, using exactly the same final reader.
    """
    if not isinstance(prior, Prior):
        raise ValueError('motion prior needed')
    prior.validate()
    codes = tuple(codes)
    if (type(budget) is not int or not 1 <= budget <= 4 or not callable(read)
            or feedback not in ('local', 'global', 'delayed', 'fixed')
            or len(codes) not in (1, 2) or any(c not in AREAS for c in codes)
            or len(set(codes)) != len(codes)):
        raise ValueError('invalid evidence request')
    locate({}, codes[0], minimum=minimum)
    n = min(len(prior.tie), budget)
    prefix = seeds(prior, n if feedback == 'fixed' else min(n, 2))
    positions = {}
    def observe(i):
        if i in positions or len(positions) >= n:
            raise RuntimeError('invalid access to observation bank')
        margins = _values(read(i))
        positions[i] = margins
        if margins is None or feedback in ('fixed', 'delayed'):
            return np.zeros(4)
        return with_none(margins)

    run = revisit(prior.score, prior.diverse, prior.local, tuple(tuple(AREAS).index(c) for c in codes),
                  prefix, n, observe, mode='delayed' if feedback == 'fixed' else feedback,
                  tie=prior.tie)
    if tuple(positions) != run.paid:
        raise RuntimeError('budget trace disagreeing with reader')
    answers = {c:locate(positions, c, minimum=minimum) for c in codes}
    return dict(answers=answers, used=n, attempted=list(positions), budget=budget, feedback=feedback,
                valid=sum(r is not None for r in positions.values()),
                visits=[dict(**asdict(d), margins=positions[d.index]) for d in run.observations])
