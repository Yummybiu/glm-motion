"""Audit what changes when two images, or just two answer letters, are swapped.

Each question is evaluated four times, in this fixed order:
  xy (A=x), xy (A=y), yx (A=y), yx (A=x).
For existence queries x/y instead name yes/no; in that case the first
option still means 'yes' for both displays before permuting the letters.
A row contains the two (raw) option logits and the full-vocabulary winner.
We never treat an out-of-options response as evidence of either choice.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, fsum
from numbers import Real, Integral


def _sign(x):
    return int(x>0)-int(x<0)


@dataclass(frozen=True)
class Balance:
    """Four contrasts of physical x-minus-y scores (yes-minus-no for a gate)."""
    values: tuple[float, ...]
    evidence: float
    display: float
    mapping: float
    interaction: float
    existence: bool

    @property
    def answer(self):
        return _sign(self.evidence)

    @property
    def displays(self):
        return (fsum(self.values[:2])/2, fsum(self.values[2:])/2)

    @property
    def mappings(self):
        return (fsum(self.values[::2])/2, fsum(self.values[1::2])/2)

    @property
    def stable(self):
        """A conservative sign. Even a single exact tie fails consensus."""
        z={_sign(x) for x in self.values}
        return z.pop() if len(z)==1 else 0

    @property
    def letter_a(self):
        # For a picture choice, preference for the symbol A changes sign
        # under BOTH interventions. For existence it only flips with mapping.
        return self.mapping if self.existence else self.interaction


def balance(rows, *, existence=False, ids=(32,33)):
    """Return None if any row does not answer with either allowed token."""
    rows=tuple(tuple(r) for r in rows)
    if type(existence) is not bool or len(rows)!=4 or any(len(r)!=3 for r in rows):
        raise ValueError('require four raw rows and a Boolean question type')
    if (type(ids) is not tuple or len(ids)!=2 or ids[0]==ids[1] or
            any(type(x) is not int or x<0 for x in ids)):
        raise ValueError('provide two distinct nonnegative token ids')
    valid=True
    values=[]
    for j,(a,b,top) in enumerate(rows):
        if (any(isinstance(x,bool) or not isinstance(x,Real) or
                not isfinite(x) or abs(x)>1e8 for x in (a,b))
                or isinstance(top,bool) or not isinstance(top,Integral) or top<0):
            raise ValueError('malformed logits or token')
        if top not in ids:valid=False
        if top==ids[0] and a<b or top==ids[1] and b<a:
            raise ValueError('the winning token contradicts the supplied logits')
        x=(float(a)-float(b))*(-1 if j%2 else 1)
        if j>=2 and not existence:x=-x
        values.append(x)
    if not valid:return None
    a,b,c,d=values
    return Balance(tuple(values),fsum(values)/4,fsum((a,b,-c,-d))/4,
                   fsum((a,-b,c,-d))/4,fsum((a,-b,-c,d))/4,existence)


def opposite(first,second):
    """Diagnostic under a known one-of-each constraint; never a presence test."""
    if first is None or second is None:return 0
    if (not isinstance(first,Balance) or not isinstance(second,Balance)
            or first.existence or second.existence):
        raise ValueError('two picture-choice questions expected')
    return _sign(first.evidence-second.evidence)


def recommend(which,gate):
    """Require a positive existence answer and a separate unambiguous rank.

    A negative, tied, or invalid existence response yields 0 (do not issue).
    A positive gate does not certify that the preferred picture is the right one.
    """
    if which is None or gate is None:return 0
    if (not isinstance(which,Balance) or not isinstance(gate,Balance)
            or which.existence or not gate.existence):
        raise ValueError('require a rank and an existence check')
    return which.answer if gate.answer>0 else 0
