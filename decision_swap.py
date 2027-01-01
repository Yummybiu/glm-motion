"""Decompose recommendation changes without classifying an unanswered query as a wrong timestamp.

All arrays use one row per query. Index zero is a missing timestamp and
never a valid answer. Role-specific quotas are an offline diagnostic only.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _integer(a):
    x = np.asarray(a)
    if x.ndim!=1 or x.dtype.kind not in 'iu' or np.any(x<0) or np.any(x>2**53):
        raise ValueError('expected a vector of non-negative integer IDs')
    return x.astype(np.int64,copy=False)


def _answers(v,n):
    r = np.asarray(v)
    if r.shape!=(n,) or r.dtype.kind!='b':
        raise ValueError('expected one Boolean per question')
    return r


@dataclass(frozen=True)
class Ranking:
    position: np.ndarray
    confidence: np.ndarray

    def __post_init__(self):
        p = _integer(self.position).copy()
        s = np.asarray(self.confidence)
        if (s.dtype.kind not in 'fiu' or s.shape!=p.shape
                or not np.isfinite(s[p!=0]).all() or not np.isneginf(s[p==0]).all()):
            raise ValueError('no position requires negative infinity, other scores must be finite')
        s = s.astype(float,copy=True)
        if not np.isfinite(s[p!=0]).all():
            raise ValueError('score outside supported range')
        p.flags.writeable = False
        s.flags.writeable = False
        object.__setattr__(self,'position',p)
        object.__setattr__(self,'confidence',s)

    def filter(self,accepted):
        m = _answers(accepted,len(self.position))
        return Ranking(np.where(m,self.position,0),np.where(m,self.confidence,-np.inf))


def _groups(role,a,b):
    if not isinstance(a,Ranking) or not isinstance(b,Ranking):
        raise ValueError('two rankings required')
    role = _integer(role)
    if role.shape!=a.position.shape or role.shape!=b.position.shape:
        raise ValueError('unaligned rows')
    return role


def match(role,a,b,*,anchor=None):
    """Match counts for each role and keep ties. Never consult a reference.

    If anchor is given, learn cutoffs on its rows only and apply them to all
    rows. This works for a single-query diagnostic with a separate paired
    table. Report actual sent counts even when the quota is exceeded.
    """
    g = _groups(role,a,b)
    use = np.ones(len(g),bool) if anchor is None else _answers(anchor,len(g))
    masks = [np.zeros(len(g),bool) for _ in range(2)]
    quotas = {}
    for j in np.unique(g):
        take = use & (g==j)
        cap = min(int(np.sum(r.position[take]>0)) for r in (a,b))
        quotas[int(j)] = cap
        if cap:
            for m,r in zip(masks,(a,b)):
                cut = np.partition(r.confidence[take],-cap)[-cap]
                m |= (g==j) & (r.confidence>=cut)
    return a.filter(masks[0]),b.filter(masks[1]),quotas


def overlap(a,b,hit_a,hit_b):
    """Each gain is either on a shared recommendation or an exclusive one."""
    a,b = _integer(a),_integer(b)
    if a.shape!=b.shape:
        raise ValueError('unaligned questions')
    ha,hb = _answers(hit_a,len(a)),_answers(hit_b,len(a))
    if (np.any(ha & (a==0)) or np.any(hb & (b==0))
            or np.any((a==b)&(ha!=hb))):
        raise ValueError('inconsistent hit for the same query and position')
    groups = {'both':(a>0)&(b>0),'first':(a>0)&(b==0),
              'second':(a==0)&(b>0),'neither':(a==0)&(b==0)}
    return {k:dict(n=int(m.sum()),a=int((ha&m).sum()),b=int((hb&m).sum()),
                   gain=int((ha&~hb&m).sum()),loss=int((hb&~ha&m).sum()),
                   changed=int(((a!=b)&m).sum())) for k,m in groups.items()}


def cross(mask_a,mask_b,position_a,position_b,success_a,success_b):
    """Exchange answer masks and *unrestricted* ranking locations.

    Effects are differences in counts, not conditional percentages.
    The two terms split the interaction equally. A method that reranks
    after filtering can have an additional residual outside this table.
    """
    p,q = _integer(position_a),_integer(position_b)
    sa,sb = _answers(mask_a,len(p)),_answers(mask_b,len(p))
    ha,hb = _answers(success_a,len(p)),_answers(success_b,len(p))
    overlap(p,q,ha,hb)
    observed = {}
    for key,m in (('a',sa),('b',sb)):
        for name,r,h in (('a',p,ha),('b',q,hb)):
            observed[key+name] = dict(hit=int((h&m).sum()),sent=int(m.sum()),
                                       missing=int(((r==0)&m).sum()))
    aa,ab,ba,bb = (observed[k]['hit'] for k in ('aa','ab','ba','bb'))
    return dict(cells=observed,selection=(aa+ab-ba-bb)/2,
                location=(aa+ba-ab-bb)/2,interaction=aa-ab-ba+bb)


def bounds(role,rank,hits,capacity):
    """Exact minimum and maximum hits for a role-specific top-k with tied cutoffs."""
    g = _groups(role,rank,rank)
    h = _answers(hits,len(g))
    if (np.any(h&(rank.position==0)) or not isinstance(capacity,dict)
            or any(type(j) is not int or type(k) is not int or k<0 for j,k in capacity.items())
            or set(capacity)!=set(g.tolist())):
        raise ValueError('one explicit capacity per role, and no missing hit')
    lo,hi,ambiguous = 0,0,0
    for j,k in capacity.items():
        s = (g==j)&(rank.position!=0)
        if k>int(s.sum()):
            raise ValueError('capacity exceeds available candidates')
        if not k:
            continue
        cut = np.partition(rank.confidence[s],-k)[-k]
        top = s&(rank.confidence>cut)
        ties = s&(rank.confidence==cut)
        need = k-int(top.sum())
        fixed = int((h&top).sum())
        low = max(0,need-int((~h&ties).sum()))
        high = min(need,int((h&ties).sum()))
        lo += fixed+low
        hi += fixed+high
        ambiguous += int(high!=low)
    return dict(n=sum(capacity.values()),lo=lo,hi=hi,ambiguous=ambiguous)
