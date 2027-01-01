"""Choose follow-up wrist readings for a nominated action on a 1 Hz grid.

Two cheap signed scores per second, plus optional forecasted hand activity.
Only a callback can supply a new visual judgement. Ranking uses no pictures
or reference annotations. The action index does not move after a review.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import wrist_budget as wb


def _around(path, sign, site):
    """For each hypothesized path, find a complete interval containing site."""
    m,n = path.shape
    sequence = np.broadcast_to(sign,(m,n)).copy()
    if m>1:
        if m!=2*n+1:
            raise ValueError('wrong number of interventions')
        u = np.arange(n)
        sequence[1+u,u] = 1
        sequence[1+n+u,u] = -1
    grid = np.arange(n)
    a = np.where(path & (grid<=site),grid,-1).max(1)
    d = np.where(path & (grid>=site),grid,n).min(1)
    free = (grid>a[:,None]) & (grid<d[:,None]) & (sequence<0)
    b = np.where(free,grid,n).min(1)
    c = np.where(free,grid,-1).max(1)
    k = np.arange(m)
    valid = ((a>=0) & (d<n) & (b<=site) & (c>=site) &
             (b-a<=4) & (d-c<=4) & (sequence[k,a.clip(0)]>0) &
             (sequence[k,d.clip(max=n-1)]>0))
    unknown = (sequence==0) & (grid>=b[:,None]) & (grid<=c[:,None])
    result = np.stack((a,b,c,d),1)
    result[~valid|unknown.any(1)] = -1
    return result


@dataclass(frozen=True)
class Analysis:
    site: int
    original: tuple[int,int,int,int]
    if_held: tuple
    if_free: tuple
    priorities: dict

    def choose(self, method='target', count=2):
        if type(method) is not str or method not in self.priorities:
            raise ValueError('unknown method')
        return wb.select(self.priorities[method],count,spread=method in
                         ('target','unweighted','change','switch','swing','activity','risk'))


def analyze(first,second,site,*,activity=None):
    """Compute max-sum alternatives at every candidate second.

    Both scores must already be on the same scale. The no-motion control
    shares every weight except the factor derived from the motion prior.
    The gap is a relative path score, not a calibrated probability.
    """
    x,y,v = wb._scores(first,second)
    n = len(v)
    if type(site) is not int or not 0<=site<n:
        raise ValueError('action outside recording')
    move = np.zeros(n) if activity is None else wb._numbers(activity,(n,))
    if np.any((move<0)|(move>1)):
        raise ValueError('expected motion in [0,1]')
    path,utility = wb._paths(v)
    support = _around(path,np.sign(v),site)
    if support[0,0]<0:
        raise ValueError('action outside a complete rest')
    a,b,c,d = original = tuple(map(int,support[0]))
    positive = support[1:n+1]
    negative = support[n+1:]
    valid = (positive[:,0]>=0) & (negative[:,0]>=0)
    delta = (positive-negative).reshape(n,2,2).sum(-1)
    lost = (positive[:,0]>=0) != (negative[:,0]>=0)
    change = np.where(valid,np.abs(delta).max(1).clip(0,6)/6.,lost.astype(float))
    gap = abs(utility[1:n+1]-utility[n+1:])
    swing = np.exp(-gap/2.)
    scale,_ = wb._base_scale(v)
    weak = np.exp(-abs(v)/scale)
    doubt = .5*weak+.5*((x>0)!=(y>0))
    pos = np.arange(n)
    dist = np.min(abs(pos[:,None]-np.asarray(original)),1)
    nearby = np.exp(-dist/3.)
    # Prefer changes to this particular rest, discount hard-to-overturn paths.
    risk = change*swing*(.5+.5*nearby)
    value = risk*(.5+.5*doubt)
    def fixed(i,j):
        return 2.*(pos==i)+(pos==j)
    priorities = dict(target=value*(1.+move),unweighted=value,risk=risk,change=change,
                    swing=swing,switch=nearby*doubt,weak=weak,dissent=doubt,activity=move,
                    near=1./(1.+abs(pos-site)),inner=fixed(b,c if b!=c else d),
                    outer=fixed(a,d),end=fixed(c,max(b,c-1) if b<c else d),
                    start=fixed(b,min(c,b+1) if b<c else a),
                    bracket_end=fixed(c,d),bracket_start=fixed(a,b))
    def freeze(rows):
        return tuple(tuple(map(int,r)) if r[0]>=0 else None for r in rows)
    return Analysis(site,original,freeze(positive),freeze(negative),
                    {k:tuple(map(float,u)) for k,u in priorities.items()})


def review(first,second,site,read,*,activity=None,method='target',policy='guard'):
    """Pay at most two new wrist instants, then decode with the original DP.

    The caller retains the old timeline. A revised candidate can disappear.
    A proposal does not certify continuous release between observed frames.
    """
    from wrist_index import decode
    p = analyze(first,second,site,activity=activity)
    chosen = p.choose(method)
    v,lock,log = wb.amend(first,second,chosen,read,policy=policy)
    route = decode(v.tolist(),lock.tolist(),list(range(len(v))),1,'protected')
    s = _around(np.asarray([route],bool),np.sign(v),site)[0]
    return dict(site=site,prior=p.original,chosen=chosen,observations=log,method=method,
                policy=policy,updated=tuple(map(int,s)) if s[0]>=0 else None)
