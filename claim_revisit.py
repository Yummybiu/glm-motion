"""Budgeted verification of one local claim on a one-second wrist index.

The planner sees the cheap index and forecasts, never the verification reader.
Callbacks receive a timestamp and an explicit readout contract. A choice
between two tied cheap nominations requires checking both original images.
These results describe a single instant, never a continuous time interval.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import Optional


PREDICTORS = ('hold','linear','e2d')
CLAIMS = ('phone','head')
READERS = ('binary','rank','adapt','reverse')
CLUES = ('repeat','near','far','second','closest','shuffle','cue','cv','combined','other',
         'weak','time','reverse','flip','static') + PREDICTORS + tuple('mix.'+k for k in PREDICTORS)


def _real(x):
    return type(x) in (float,int) and isfinite(x)


@dataclass(frozen=True)
class Slot:
    tick: int
    score: float
    appearance: float
    geometry_rgb: float
    other: float
    motion: float
    forecasts: Optional[tuple[float,float,float]] = None

    def __post_init__(self):
        if type(self.tick) is not int or self.tick<0:
            raise ValueError('non-negative integer second required')
        if not all(_real(x) for x in (self.score,self.appearance,self.geometry_rgb,self.other,self.motion)):
            raise ValueError('finite index scalar required')
        if self.forecasts is not None and (type(self.forecasts) is not tuple or
                len(self.forecasts)!=3 or not all(_real(v) for v in self.forecasts)):
            raise ValueError('supply hold, linear and E2D together')


@dataclass(frozen=True)
class Plan:
    claim: str
    first: Optional[int]
    rival: Optional[int]
    status: str
    alternatives: tuple[tuple[str,int],...]

    def __post_init__(self):
        if self.claim not in CLAIMS or self.status not in ('unique','pair','tied','empty'):
            raise ValueError('unexpected question or status')
        if (self.first is not None)!=(self.status in ('unique','pair')) or (
                (self.rival is not None)!=(self.status=='pair')):
            raise ValueError('inconsistent nomination')
        for v in (self.first,self.rival):
            if v is not None and (type(v) is not int or v<0):
                raise ValueError('invalid instant')
        if self.status=='pair' and self.first==self.rival:
            raise ValueError('two different instants required')
        if type(self.alternatives) is not tuple or (self.alternatives and self.status!='unique'):
            raise ValueError('alternatives belong to unique first hits only')
        used=set()
        for kv in self.alternatives:
            if type(kv) is not tuple or len(kv)!=2:
                raise ValueError('invalid alternative')
            k,v=kv
            if (k not in CLUES or k in used or type(v) is not int or v<0 or v==self.first):
                raise ValueError('inconsistent alternative')
            used.add(k)

    def alternative(self,route,weak):
        if route not in CLUES or type(weak) is not bool:
            raise ValueError('unsupported selection rule')
        if self.rival is not None:return self.rival
        if route in ('repeat','reverse'):
            route='near' if weak==(route=='repeat') else 'far'
        return dict(self.alternatives).get(route)


def prepare(key,claim,slots):
    """Freeze possible second requests before a single expensive photo is read."""
    if type(key) is not str or not key or claim not in CLAIMS:
        raise ValueError('need a stable request key and supported claim')
    pool=tuple(slots)
    if not all(isinstance(s,Slot) for s in pool) or len({s.tick for s in pool})!=len(pool):
        raise ValueError('at most one slot per second')
    def coin(s):
        return sha256((key+'|'+claim+'|'+str(s.tick)).encode()).digest()
    eligible=[s for s in pool if s.score>0]
    if not eligible:return Plan(claim,None,None,'empty',())
    best=max(s.score for s in eligible)
    tied=sorted((s for s in eligible if s.score==best),key=coin)
    top=tied[0]
    if len(tied)>2:return Plan(claim,None,None,'tied',())
    if len(tied)>1:return Plan(claim,top.tick,tied[1].tick,'pair',())
    rest=[s for s in eligible if s.tick!=top.tick]
    all_rest=[s for s in pool if s.tick!=top.tick]
    order={}
    def put(k,z,score):
        if z:
            order[k]=max(z,key=lambda s:(score(s),coin(s))).tick
    plain=lambda s:s.score
    put('weak',all_rest,plain)
    if rest:
        near=[s for s in rest if abs(s.tick-top.tick)<=2]
        far=[s for s in rest if abs(s.tick-top.tick)>2]
        put('near',near or rest,plain)
        put('far',far or rest,plain)
        put('closest',rest,lambda s:(-abs(s.tick-top.tick),s.score))
        put('second',rest,plain)
        put('shuffle',rest,coin)
        put('cv',rest,lambda s:s.appearance)
        put('combined',rest,lambda s:s.geometry_rgb)
        put('cue',rest,lambda s:s.motion)
        put('time',rest,lambda s:-s.tick)
        put('other',rest,lambda s:s.other)
        possible=[s for s in rest if s.forecasts is not None]
        for j,k in enumerate(PREDICTORS):
            if possible:
                put(k,possible,lambda s:s.forecasts[j])
                # Sum of ordinal ranks with midpoint ties avoids mixing logit
                # scales with pose distances. Both counts refer to the same set.
                def mix(s):
                    return sum((s.score>t.score)-(s.score<t.score)+
                               (s.forecasts[j]>t.forecasts[j])-(s.forecasts[j]<t.forecasts[j])
                               for t in possible)
                put('mix.'+k,possible,mix)
            else:
                put(k,rest,plain)
                put('mix.'+k,rest,plain)
    return Plan(claim,top.tick,None,'unique',tuple(sorted(order.items())))


@dataclass(frozen=True)
class Reading:
    tick: int
    claim: str
    kind: str
    score: Optional[float]
    weak: bool

    def __post_init__(self):
        if type(self.tick) is not int or self.tick<0 or self.claim not in CLAIMS:
            raise ValueError('invalid request')
        if self.kind not in ('rank','binary') or type(self.weak) is not bool:
            raise ValueError('invalid reader')
        if self.score is None:
            if self.weak:raise ValueError('no observations cannot provide support')
        elif not _real(self.score) or (self.score>0 and not self.weak):
            raise ValueError('invalid response strength')

    @property
    def rows(self):
        return 2 if self.kind=='binary' else 5

    @property
    def passed(self):
        return self.score is not None and self.score>0

    @classmethod
    def binary(cls,tick,claim,a,b):
        if not (_real(a) and _real(b)):raise ValueError('expected two signed margins')
        return cls(tick,claim,'binary',.5*a+.5*b,max(a,b)>0)

    @classmethod
    def rank(cls,tick,claim,requested,best_other):
        if not (_real(requested) and _real(best_other)):
            raise ValueError('scores must be relative to unclear')
        return cls(tick,claim,'rank',requested-max(best_other,0.),requested>0)


@dataclass(frozen=True)
class Result:
    reads: tuple[Reading,...]
    pick: Optional[Reading]
    reason: str

    @property
    def rows(self):
        return sum(x.rows for x in self.reads)


def run(plan,read,*,route='repeat',reader='adapt',limit=2,continue_on_pass=False):
    """Use one or two original views. A rejected or malformed view cannot win."""
    if (not isinstance(plan,Plan) or not callable(read) or route not in CLUES
            or reader not in READERS or type(limit) is not int or limit not in (1,2)
            or type(continue_on_pass) is not bool):
        raise ValueError('invalid plan or budget')
    kind=reader
    if reader in ('adapt','reverse'):
        kind='binary' if (plan.claim=='phone')==(reader=='adapt') else 'rank'
    used=[]
    def visit(i):
        result=read(i,plan.claim,kind)
        if not isinstance(result,Reading) or (result.tick,result.claim,result.kind)!=(i,plan.claim,kind):
            raise ValueError('observation is for a different request')
        used.append(result)
        return result
    if plan.first is None:
        return Result((),None,plan.status)
    if plan.rival is not None and limit==1:
        return Result((),None,'unresolved_pair')
    first=visit(plan.first)
    if limit==2 and (plan.rival is not None or not first.passed or continue_on_pass):
        if route=='flip':
            route='near' if (plan.first%2==0) else 'far'
        if route=='static':
            route='near' if plan.claim=='head' else 'far'
        i=plan.alternative(route,first.weak)
        if i is not None:visit(i)
    receipt=tuple(used)
    if plan.rival is not None and any(x.score is None for x in used):
        return Result(receipt,None,'incomplete_pair')
    valid=[x for x in used if x.passed]
    if not valid:return Result(receipt,None,'no_support')
    best=max(x.score for x in valid)
    winners=[x for x in valid if x.score==best]
    if len(winners)!=1:return Result(receipt,None,'unresolved_pair')
    return Result(receipt,winners[0],'supported')
