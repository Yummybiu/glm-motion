"""Choose and reconcile two wrist instants around a fixed answer.

Privately indexed 1 Hz scores are supplied by the caller. A decoder gets
only the authorized picture(s). The output proposes a revised candidate,
never a certificate of continuous inactivity between sampled instants.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from anchor_review import analyze, _around
from wrist_budget import Wrist, amend, _scores
from wrist_index import decode
from wrist_pair import Decision, align


def _check(x):
    if x is not None and not isinstance(x,Decision):
        raise ValueError('each answer must be a Decision or missing')
    return x


def aligned(forward,backward,role='hold',*,strict=False):
    """Align the swapped pictures. Input rows use wrist_pair.prompts(True)."""
    if type(strict) is not bool:
        raise ValueError('choose a boolean strictness')
    for raw in (forward,backward):
        if not isinstance(raw,(list,tuple)):
            raise ValueError('missing comparator rows')
        for row in raw:
            if not isinstance(row,(tuple,list)) or len(row)!=3:
                raise ValueError('expected two logits and one token ID')
            a,b,t = row
            if (not all(type(v) in (float,int) for v in row) or
                    (t==32 and a<b) or (t==33 and b<a)):
                raise ValueError('prediction contradicts its logits')
    out = []
    for a,b in align(forward,backward,role):
        if a is None or b is None or strict and (not a.stable or a.stable!=b.stable):
            out.append(None)
        else:
            out.append(Decision(a.support,b.support))
    return tuple(out)


def _bounds(bounds):
    if (type(bounds) not in (tuple,list) or len(bounds)!=4 or
            not all(type(v) is int for v in bounds) or
            not 0<=bounds[0]<bounds[1]<=bounds[2]<bounds[3] or
            max(bounds[1]-bounds[0],bounds[3]-bounds[2])>4):
        raise ValueError('expected four ordered indices of a complete episode')
    return tuple(bounds)


def choices(bounds):
    """Second exposure for a vote of -1, 0, +1 at the last free candidate."""
    a,b,c,d = _bounds(bounds)
    fallback = c-1 if b<c else d
    return (d, fallback, c-2 if c-2>=b else fallback)


@dataclass(frozen=True)
class Visit:
    bounds: tuple[int,int,int,int]
    positions: tuple[int,int]
    policy: str
    first: Decision | None
    data: tuple[Decision | None,Decision | None]

    def __post_init__(self):
        a,b,c,d = _bounds(self.bounds)
        if (type(self.bounds) is not tuple or type(self.positions) is not tuple or
                len(self.positions)!=2 or not all(type(i) is int and i>=0 for i in self.positions)
                or len(set(self.positions))!=2 or type(self.policy) is not str
                or self.policy not in ('adaptive','inverse','once','given')
                or type(self.data) is not tuple or len(self.data)!=2):
            raise ValueError('invalid two-image receipt')
        for v in self.data+(self.first,):
            _check(v)
        if self.policy=='given':
            if self.first is not None:
                raise ValueError('fixed exposure cannot use a first result')
        elif self.policy=='once':
            if self.first!=self.data[0]:
                raise ValueError('first independent answer was replaced')
        else:
            sign = 0 if self.first is None else self.first.stable
            expected = choices(self.bounds)[1+sign*(1 if self.policy=='adaptive' else -1)]
            if self.positions!=(c,expected):
                raise ValueError('second exposure does not follow the observed vote')


def acquire(bounds,read,*,second=None,compare=None,invert=False):
    """Observe c first, then commit a second position before reading it.

    read(i) returns a two-order Decision or None. compare(i,j) is optional.
    It must return a pair of judgments aligned to the requested instants.
    Using it after read(c) has additional compute cost and must be charged.
    """
    a,b,c,d = _bounds(bounds)
    if (not callable(read) or compare is not None and not callable(compare)
            or type(invert) is not bool):
        raise ValueError('invalid callbacks')
    if second is not None:
        if type(second) is not int or second not in choices(bounds) or invert:
            raise ValueError('unsupported fixed comparison')
        j = second
        first = None
        policy = 'given'
    else:
        first = _check(read(c))
        sign = first.stable if first else 0
        j = choices(bounds)[1+sign*(-1 if invert else 1)]
        policy = 'inverse' if invert else 'adaptive'
    if compare is None:
        if second is not None:
            first = _check(read(c))
            policy = 'once'
        votes = (first,_check(read(j)))
    else:
        votes = compare(c,j)
    return Visit((a,b,c,d),(c,j),policy,first,votes)


def revise(first,second,site,receipt,*,policy='guard'):
    """Only update visited positions. Keep the prior, conflict and abstention."""
    if not isinstance(receipt,Visit):
        raise ValueError('missing visit')
    x,y,v = _scores(first,second)
    if (type(site) is not int or not 0<=site<len(v) or
            receipt.bounds[-1]>=len(v) or any(t>=len(v) for t in receipt.positions)):
        raise ValueError('receipt is outside the clip')
    def edge(values,locks):
        path = decode(values.tolist(),locks.tolist(),list(range(len(v))),1,'protected')
        around = _around(np.array([path]),np.sign(values),site)[0]
        return tuple(map(int,around)) if around[0]>=0 else None
    old,locked,_ = amend(x,y,[],lambda _:None)
    base = edge(old,locked)
    if base!=receipt.bounds:
        raise ValueError('stale episode or action moved')
    votes = dict(zip(receipt.positions,receipt.data))
    def sensor(i):
        d = votes[i]
        # One picture already contains both hands. Duplicate its answer
        # only to satisfy the original two-wrist empty-hand convention.
        value = (d.first,d.second) if d is not None else None
        return Wrist(value,value)
    values,lock,trace = amend(x,y,receipt.positions,sensor,policy=policy)
    if policy=='replace':
        # Unreadable pictures cannot overwrite observations with zero.
        for log in trace:
            i = log['index']
            if votes[i] is None:
                values[i],lock[i] = old[i],locked[i]
                log.update(value=float(old[i]),locked=bool(locked[i]))
    return dict(site=site,prior=base,positions=receipt.positions,updated=edge(values,lock),
                trace=trace,review_only=True)


def revisit(first,second,site,read,*,compare=None,invert=False):
    """Adaptive two-instant review on a signed per-second index."""
    plan = analyze(first,second,site)
    visit = acquire(plan.original,read,compare=compare,invert=invert)
    return visit,revise(first,second,site,visit)
