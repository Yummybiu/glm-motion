"""Compare two independent rankings with a fixed return count for each question.

Keep exact ties at each cutoff. The joint success bounds are attainable under
independent tie resolutions. These are diagnostic quotas, not online thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Ranked:
    clip: str
    score: float
    correct: bool

    def __post_init__(self):
        if (type(self.clip) is not str or not self.clip.strip() or type(self.correct) is not bool
                or type(self.score) not in (int,float) or not isfinite(self.score)):
            raise ValueError('invalid ranked prediction')


@dataclass(frozen=True)
class Cut:
    required: frozenset[str]
    optional: frozenset[str]
    available: int
    left: int
    take: int
    missing: int

    @property
    def limits(self):
        n = len(self.required)
        return (n+max(0,self.left-self.available+len(self.optional)),
                n+min(self.left,len(self.optional)))


def truncate(rows, count):
    """Sets hold only correct predictions. Incorrect or unresolved ones still cost."""
    rows=tuple(rows)
    if (type(count) is not int or count<0 or any(not isinstance(r,Ranked) for r in rows)
            or len({r.clip for r in rows})!=len(rows)):
        raise ValueError('expected one ranked prediction per clip and a nonnegative quota')
    if not rows or not count:
        return Cut(frozenset(),frozenset(),0,0,0,count)
    take=min(count,len(rows))
    pivot=sorted((r.score for r in rows),reverse=True)[take-1]
    required=[r for r in rows if r.score>pivot]
    optional=[r for r in rows if r.score==pivot]
    found=lambda part:frozenset(r.clip for r in part if r.correct)
    return Cut(found(required),found(optional),len(optional),take-len(required),take,count-take)


def bounds(first,second,first_count,second_count):
    """Exact min/max of pairs of correct hits over all ties at both thresholds."""
    a,b=truncate(first,first_count),truncate(second,second_count)
    both=len(a.required & b.required)
    ar=len(a.optional & b.required)
    br=len(b.optional & a.required)
    shared=len(a.optional & b.optional)
    # First spend spare picks outside the union of possible double hits.
    # Of the remaining picks only the shared slots can be filled safely,
    # and each such slot is safe for at most one side.
    need_a=max(0,a.left-(a.available-ar-shared))
    need_b=max(0,b.left-(b.available-br-shared))
    worst=both+max(0,need_a+need_b-shared)
    # A hit with a required partner costs just one slot. Take it first.
    best=(both+min(a.left,ar)+min(b.left,br)
          +min(max(0,a.left-ar),max(0,b.left-br),shared))
    return dict(first=a.limits,second=b.limits,paired=(worst,best),
                used=(a.take,b.take),missing=(a.missing,b.missing))
