"""Find two different witnesses for nested visual properties under one shared budget.

A witness for one question must satisfy both properties. A witness for
the other must satisfy the weaker property and contradict the stronger
one. The selector only sees cheap proposals and receipts for paid visits.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from typing import Optional


ORDER = ('visible', 'contact', 'hold', 'whole')


def _number(x):
    return type(x) in (float, int) and isfinite(x) and abs(x) <= 1.e6


def _check_roles(weak, strong):
    if (weak not in ORDER or strong not in ORDER
            or ORDER.index(weak) >= ORDER.index(strong)):
        raise ValueError('expected nested visual relations')


@dataclass(frozen=True)
class Proposal:
    """Ordinal estimates in [0,1] and a deterministic tie breaker, never a label."""
    key: str
    time: int
    grip: float
    height: float
    span: float

    def __post_init__(self):
        if (type(self.key) is not str or not self.key.strip() or len(self.key) > 256
                or type(self.time) is not int or not 0 <= self.time < 2**53
                or not all(_number(v) and 0 <= v <= 1
                           for v in (self.grip, self.height, self.span))):
            raise ValueError('invalid proposal')


@dataclass(frozen=True)
class Vote:
    """Signed score for two yes/no questions. Larger means stronger support."""
    weak: Optional[float]
    strong: Optional[float]

    def __post_init__(self):
        if not all(v is None or _number(v) for v in (self.weak, self.strong)):
            raise ValueError('invalid signed score')

    @property
    def margins(self):
        a,b = self.weak,self.strong
        if a is None or b is None:
            return (None,None)
        return min(a,b),min(a,-b)


@dataclass(frozen=True)
class Look:
    point: Proposal
    goal: int
    vote: Vote
    priority: float

    def __post_init__(self):
        if (not isinstance(self.point,Proposal) or not isinstance(self.vote,Vote)
                or type(self.goal) is not int or self.goal not in (0,1)
                or not _number(self.priority)):
            raise ValueError('invalid readout')


def weights(point, weak, strong):
    """Prioritize likely witnesses, without requiring that either exists."""
    _check_roles(weak,strong)
    if not isinstance(point, Proposal):
        raise ValueError('proposal required')
    h,y = point.grip,point.height
    lifted = .55*h + .45*y
    ambiguous = 1 - abs(2*h-1)
    first = lifted if strong == 'whole' else h
    if weak == 'hold':  # Still grasping, looking for support by the ground
        second = .55*h + .45*(1-y)
    elif weak == 'contact':
        second = .35*h + .35*ambiguous + .30*(1-y)
    elif strong == 'contact':
        second = .60*ambiguous + .20*(1-h) + .20*(1-y)
    elif strong == 'whole':
        second = .45*ambiguous + .20*h + .35*(1-y)
    else:
        second = .70*ambiguous + .30*(1-y)
    return first,second


def _distinct(points):
    if (not all(isinstance(p,Proposal) for p in points)
            or len({p.key for p in points}) != len(points)
            or len({p.time for p in points}) != len(points)):
        raise ValueError('distinct timestamps and picture keys required')


def _similar(p,q):
    d = (p.grip-q.grip)**2 + (p.height-q.height)**2 + (p.span-q.span)**2
    return exp(-d/.12)


def _next(pool, paid, weak, strong, feedback):
    target = len(paid) % 2
    # Deliberately keep the first two proposals identical with or without feedback.
    active = len(paid) >= 2 and feedback != 'fixed'

    def margin(r, goal):
        j = 1-goal if feedback == 'inverted' else goal
        return r.vote.margins[j]

    if active:
        filled = [any((margin(r,g) or 0)>0 for r in paid) for g in range(2)]
        if filled[0] != filled[1]:
            target = int(filled[0])

    def priority(p):
        score = weights(p,weak,strong)[target]
        if active:
            penalty = max((_similar(p,r.point) for r in paid
                          if (margin(r,target) or 0) <= 0),default=0.)
            score -= .35*penalty
        return score

    candidate = min(pool,key=lambda p:(-priority(p),p.key))
    return candidate,target,priority(candidate)


def visit(proposals, weak, strong, observe, *, budget=4, feedback='active'):
    """Pay for each distinct timestamp once. The callback sees only its key.

    Both scores must be obtained from the same observation. A missing
    observation consumes its slot and cannot be retried without a new visit.
    """
    _check_roles(weak,strong)
    if (not callable(observe) or type(budget) is not int or budget<0
            or feedback not in ('active','fixed','inverted')):
        raise ValueError('invalid budget or reader')
    candidates = tuple(proposals)
    _distinct(candidates)
    available = {p.key:p for p in candidates}
    paid = []
    while available and len(paid) < budget:
        p,g,value = _next(tuple(available.values()),paid,weak,strong,feedback)
        del available[p.key]
        vote = observe(p.key)
        if vote is None:
            vote = Vote(None,None)
        paid.append(Look(p,g,vote,value))
    return tuple(paid)


def select(paid, *, positive=False, distinct=False):
    """Return original paid observations. Preserve ties by key, never by time.

    By default the two questions are ranked independently. Choosing the
    same time twice exposes a collision. Forcing distinct results maximizes
    the sum of margins and returns no pair when fewer than two are available.
    """
    if type(positive) is not bool or type(distinct) is not bool:
        raise ValueError('invalid selection options')
    paid = tuple(paid)
    if not all(isinstance(r,Look) for r in paid):
        raise ValueError('invalid receipt')
    _distinct([r.point for r in paid])
    options = []
    for g in (0,1):
        possible = [(-r.vote.margins[g],r.point.key,r) for r in paid
                    if r.vote.margins[g] is not None
                    and (not positive or r.vote.margins[g]>0)]
        options.append(sorted(possible))
    if not distinct:
        return tuple(v[0][2] if v else None for v in options)
    best = min(((i+j,a,b,r,s) for i,a,r in options[0] for j,b,s in options[1]
                if a!=b),default=None)
    return (None,None) if best is None else best[-2:]
