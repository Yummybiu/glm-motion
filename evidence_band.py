"""Spend scarce wrist views on a conjunction such as visible AND not touching.

The order is a cheap candidate score, not video time. Two uncertain cut
points on that order delineate a band of interest, which may be empty.
Each paid picture contributes signed evidence about BOTH properties.
The gate is a retrieval heuristic, not a probability of physical contact.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import numpy as np

from contrast_visit import Vote, Proposal


WEIGHT={('visible','contact'):.80,('hold','whole'):.55,('visible','whole'):.65}


def support(receipt, feedback='direct'):
    """Compatibility of a picture with low, desired, or high evidence."""
    if not isinstance(receipt,Vote) or feedback not in (
            'direct','reverse','binary','ordinal','fixed'):
        raise ValueError('unknown evidence setting')
    u,v=receipt.weak,receipt.strong
    if u is None or v is None or feedback=='fixed':
        return (0.,0.,0.)
    triple=min(-u,-v),min(u,-v),min(u,v)
    if feedback=='binary':
        return (0.,2. if triple[1]>0 else -2.,0.)
    if feedback=='ordinal':
        return tuple(2. if item>0 else 0. for item in triple)
    if feedback=='reverse':
        triple=triple[::-1]
    return tuple(min(4.,max(-4.,2.*value)) for value in triple)


def interval_mass(order,observations):
    """Marginalize all n+1 choose two distinct cuts and n+1 empty bands.

    For [a,b), the configuration weight factorizes into a prefix factor
    A[a] and B[b]. Sum A[:r+1] * sum B[r+1:] for the mass covering r.
    The denominator is sum_b B[b]*sum A[:b+1]. Time and storage are O(n).
    """
    order=tuple(order)
    n=len(order)
    if (not n or not all(type(key) is str and key.strip() for key in order)
            or len(set(order))!=n or not set(observations).issubset(order)):
        raise ValueError('expected a distinct ordering of all observation keys')
    if len(observations)>32:
        raise ValueError('at most 32 evidence updates per query')
    values=np.asarray([observations.get(key,(0.,0.,0.)) for key in order],dtype=float)
    if values.shape!=(n,3) or not np.isfinite(values).all() or np.max(abs(values))>4.:
        raise ValueError('invalid per-state log evidence')
    loga=np.r_[0.,np.cumsum(values[:,0]-values[:,1])]
    logb=np.r_[0.,np.cumsum(values[:,1]-values[:,2])]
    a=np.exp(loga-loga.max())
    b=np.exp(logb-logb.max())
    s=a.cumsum()
    rev=b[::-1].cumsum()[::-1]
    denom=s@b
    prob=s[:-1]*rev[1:]/denom
    if not np.isfinite(prob).all() or np.any(prob>1.+1.e-10) or denom<=0:
        raise ArithmeticError('unstable witness scores')
    return dict(zip(order,map(float,np.minimum(prob,1.))))


def arrange(forecasts, weak, strong, *, basis='mixed'):
    """Build alternative orderings from the same cheap camera index."""
    if (weak,strong) not in WEIGHT or basis not in ('mixed','visual','height','time','reverse_time'):
        raise ValueError('unsupported relationship or ordering')
    branches=tuple(tuple(branch) for branch in forecasts)
    if not branches or not branches[0] or not all(
            isinstance(p,Proposal) for branch in branches for p in branch):
        raise ValueError('one or more proposal sets required')
    source=branches[0]
    if len({p.key for p in source})!=len(source) or len({p.time for p in source})!=len(source):
        raise ValueError('cannot revisit the same picture or time')
    coeff=WEIGHT[weak,strong]
    def index(p):
        return p.key,p.time,p.grip
    def score(p):
        if basis=='time':return p.time
        if basis=='reverse_time':return -p.time
        if basis=='visual':return p.grip
        if basis=='height':return p.height
        return coeff*p.grip+(1-coeff)*p.height
    canon=sorted(map(index,source))
    orders=[]
    for branch in branches:
        if sorted(map(index,branch))!=canon:
            raise ValueError('branch changed the available photographs or the cheap index')
        orders.append(tuple(p.key for p in sorted(branch,key=lambda p:(score(p),p.key))))
    return tuple(orders)


def endpoints(proposals):
    """Only these two pictures are shared before seeing the user question."""
    proposals=tuple(proposals)
    if (len(proposals)<2 or any(not isinstance(p,Proposal) for p in proposals)
            or len({p.key for p in proposals})!=len(proposals)
            or len({p.time for p in proposals})!=len(proposals)):
        raise ValueError('need two distinct picture candidates')
    first=min(proposals,key=lambda x:(-x.grip,x.key))
    last=min((p for p in proposals if p.key!=first.key),key=lambda x:(x.grip,x.key))
    return first.key,last.key


@dataclass(frozen=True)
class Check:
    picture: str
    time: int
    score: float
    vote: Vote

    def __post_init__(self):
        if (type(self.picture) is not str or not self.picture.strip()
                or type(self.time) is not int or self.time<0
                or type(self.score) not in (int,float) or not isfinite(self.score)
                or not 0.<=self.score<=1. or not isinstance(self.vote,Vote)):
            raise ValueError('invalid observation')


def search(forecasts,weak,strong,observe,*,limit=4,feedback='direct',
           basis='mixed',early=False,stop_update=None,swap=False):
    """Query-observation loop. A failed or uncertain read still spends a slot."""
    if (type(limit) is not int or not 2<=limit<=32 or not callable(observe)
            or type(early) is not bool or type(swap) is not bool
            or stop_update is not None and (type(stop_update) is not int or stop_update<0)):
        raise ValueError('invalid evidence budget')
    support(Vote(None,None),feedback)
    sets=tuple(tuple(g)for g in forecasts)
    orders=arrange(sets,weak,strong,basis=basis)
    seed=endpoints(sets[0])
    todo={p.key:p.time for p in sets[0]}
    observed={};seen=[]
    for j in range(min(limit,len(todo))):
        score=0.
        if j<2:
            key=seed[j]
        else:
            if early and any(r.vote.margins[1] is not None and r.vote.margins[1]>0 for r in seen):
                break
            per=[interval_mass(order,observed)for order in orders]
            means={i:sum(p[i] for p in per)/len(per) for i in todo}
            key=min(todo,key=lambda i:(-means[i],i))
            score=means[key]
        vote=observe(key)
        likelihood=support(vote,feedback)
        seen.append(Check(key,todo.pop(key),score,vote))
        if stop_update is None or j<stop_update:
            observed[seed[1-j] if swap and j<2 else key]=likelihood
    return tuple(seen)


def decide(checks,*,require_support=True):
    """Report only a visited witness and never infer continuity from it."""
    checks=tuple(checks)
    if (type(require_support) is not bool or not all(isinstance(r,Check) for r in checks)
            or len({r.picture for r in checks})!=len(checks)
            or len({r.time for r in checks})!=len(checks)):
        raise ValueError('invalid evidence list')
    available=(r for r in checks if r.vote.margins[1] is not None and (
        r.vote.margins[1]>0 or not require_support))
    return min(available,default=None,key=lambda r:(-r.vote.margins[1],r.picture))
