"""Historical contrasts for a pair of nested yes/no questions. No threshold sweep."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from statistics import median

from contrast_visit import Vote, _check_roles


def _name(x):
    return type(x) is str and bool(x.strip()) and len(x)<=256


@dataclass(frozen=True)
class Example:
    """One old picture. Unknown signs must be zero, never converted to no."""
    owner: str
    key: str
    reading: Vote
    weak: int
    strong: int

    def __post_init__(self):
        if (not _name(self.owner) or not _name(self.key) or not isinstance(self.reading,Vote)
                or any(type(v) is not int or v not in (-1,0,1) for v in (self.weak,self.strong))):
            raise ValueError('incomplete contrast example')


@dataclass(frozen=True)
class Axis:
    neg: int
    pos: int
    center: float
    unit: float
    fallback: bool

    def __post_init__(self):
        if (any(type(i) is not int or i<0 for i in (self.neg,self.pos))
                or type(self.fallback) is not bool or
                any(type(x) not in (int,float) or not isfinite(x) or abs(x)>1e6
                    for x in (self.center,self.unit)) or self.unit<=0
                or (not self.fallback and min(self.neg,self.pos)<3)
                or (self.fallback and (self.center,self.unit)!=(0.,1.))):
            raise ValueError('invalid reference axis')

    def convert(self,v,mode):
        if mode not in ('both','center','unit','raw'):
            raise ValueError('unknown transform')
        if v is None:
            return None
        if type(v) not in (float,int) or not isfinite(v) or abs(v)>1e6:
            raise ValueError('invalid raw observation')
        num=v-self.center if mode in ('center','both') else v
        den=self.unit if mode in ('unit','both') else 1.
        return num/den


def _axis(rows,strong,require_weak):
    groups={-1:[],1:[]}
    for r in rows:
        if require_weak and r.weak!=1:
            continue
        label=r.strong if strong else r.weak
        v=r.reading.strong if strong else r.reading.weak
        if label and v is not None:
            groups[label].append(v)
    n,m=map(len,groups.values())
    if min(n,m)>=3:
        a,b=map(median,groups.values())
        if b>a:
            return Axis(n,m,(a+b)/2,(b-a)/2,False)
    return Axis(n,m,0.,1.,True)


@dataclass(frozen=True)
class Reference:
    weak: str
    strong: str
    excluded: str
    first: Axis
    second: Axis
    conditioned: bool

    def __post_init__(self):
        _check_roles(self.weak,self.strong)
        if (not isinstance(self.first,Axis) or not isinstance(self.second,Axis)
                or not _name(self.excluded) or type(self.conditioned) is not bool):
            raise ValueError('invalid pair of references')

    @classmethod
    def from_history(cls,weak,strong,owner,examples,*,conditioned=True):
        _check_roles(weak,strong)
        if not _name(owner) or type(conditioned) is not bool:
            raise ValueError('expected held-out person and explicit policy')
        keys=set()
        old=[]
        for r in examples:
            if not isinstance(r,Example) or r.key in keys:
                raise ValueError('one record per unique picture')
            keys.add(r.key)
            if r.owner!=owner:
                old.append(r)
        return cls(weak,strong,owner,_axis(old,False,False),_axis(old,True,conditioned),conditioned)

    def convert(self,owner,weak,strong,reading,*,mode='both'):
        """The same signed observation is used to request the next picture and to rank."""
        if (not isinstance(reading,Vote) or (owner,weak,strong)!=(self.excluded,self.weak,self.strong)
                or mode not in ('both','center','unit','raw','strong','misplaced')):
            raise ValueError('incompatible evidence, identity or transform')
        a='raw' if mode=='strong' else 'both' if mode=='misplaced' else mode
        b='both' if mode in ('strong','misplaced') else mode
        ref=self.first if mode=='misplaced' else self.second
        return Vote(self.first.convert(reading.weak,a),ref.convert(reading.strong,b))
