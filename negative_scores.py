"""Reference-only abstention from a bank of negative query maxima.

Do not infer a statistical guarantee from this rank. Repeated questions,
changed activities and data-dependent sampling violate exchangeability.
All references must be computed with the same reader and selection plan.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite


def _identifier(x):
    if type(x) is not str or not x.strip() or len(x)>256:
        raise ValueError('nonempty identifier required')
    return x


def _role(x):
    if type(x) is not str or x not in ('A','B','C','D'):
        raise ValueError('unknown region')
    return x


def _score(x):
    if type(x) not in (int,float) or not isfinite(x) or abs(x)>1.e6:
        raise ValueError('need one finite score')
    return float(x)


@dataclass(frozen=True)
class Negative:
    actor: str
    clip: str
    role: str
    maximum: float

    def __post_init__(self):
        _identifier(self.actor)
        _identifier(self.clip)
        _role(self.role)
        _score(self.maximum)


@dataclass(frozen=True)
class Receipt:
    accepted: bool
    n: int
    count: int
    ties: int
    numerator: int
    denominator: int
    reason: str


@dataclass(frozen=True)
class Gate:
    actor: str
    revision: str
    rows: tuple
    mode: str = 'pooled'

    def __post_init__(self):
        _identifier(self.actor)
        _identifier(self.revision)
        if self.mode not in ('pooled','role','worst','balanced'):
            raise ValueError('unknown reference grouping')
        if type(self.rows) is not tuple or not all(isinstance(t,Negative) for t in self.rows):
            raise ValueError('immutable reference rows required')
        keys=set()
        owner={}
        for t in self.rows:
            if (t.actor==self.actor or (t.clip,t.role) in keys
                    or owner.setdefault(t.clip,t.actor)!=t.actor):
                raise ValueError('target person, duplicate or inconsistent owner in references')
            keys.add((t.clip,t.role))

    @classmethod
    def exclude(cls,actor,revision,references,*,mode='pooled'):
        entries = tuple(references)
        if not all(isinstance(r,Negative) for r in entries):
            raise ValueError('expected negative rows')
        return cls(actor,revision,tuple(r for r in entries if r.actor!=actor),mode)

    def evaluate(self,actor,revision,role,score,*,limit=Fraction(1,10)):
        if _identifier(actor)!=self.actor or _identifier(revision)!=self.revision:
            raise ValueError('reference and query provenance mismatch')
        _role(role)
        if type(limit) is not Fraction or not 0<limit<1:
            raise ValueError('pass an exact fraction in (0,1)')
        if score is None:
            return Receipt(False,0,0,0,1,1,'missing')
        x = _score(score)
        data = self.rows
        if self.mode=='role':
            data=tuple(t for t in data if t.role==role)
        if self.mode=='worst':
            by_clip = {}
            for t in data:
                if t.clip not in by_clip or t.maximum>by_clip[t.clip].maximum:
                    by_clip[t.clip] = t
            data=tuple(by_clip.values())

        def rate(rows):
            return Fraction(1+sum(t.maximum>=x for t in rows),1+len(rows))

        if self.mode=='balanced':
            groups = [[t for t in data if t.role==g] for g in 'ABCD']
        else:
            groups = [data]
        if not all(groups):
            return Receipt(False,len(data),0,0,1,1,'insufficient')
        ratio = sum(map(rate,groups),Fraction())/len(groups)
        count = sum(t.maximum>=x for t in data)
        ties = sum(t.maximum==x for t in data)
        reason = 'accepted' if ratio<=limit else 'above_limit'
        if sum((Fraction(1,1+len(g))for g in groups),Fraction())/len(groups)>limit:
            reason = 'insufficient'
        return Receipt(ratio<=limit,len(data),count,ties,ratio.numerator,ratio.denominator,reason)
