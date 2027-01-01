"""Allocate a single visual budget across known solo recordings.

All proposal inputs are numeric and cheap. The only route for a visual
response is the callback for the selected site. No comparison of local
timestamps between different files or of separate physical episodes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from evidence_acquisition import with_none
from joint_look import REGIONS, _response, _winner


def _bounded(x,dims):
    a = np.asarray(x)
    if a.dtype.kind not in 'fiu' or a.shape!=dims or not np.isfinite(a).all():
        raise ValueError('bad gesture data')
    t = np.array(a,dtype=float,copy=True)
    if np.any((t<0)|(t>1)):
        raise ValueError('expected motion weights within unit range')
    t.setflags(write=False)
    return t


@dataclass(frozen=True)
class Directory:
    movie: tuple[int,...]
    rest: tuple[int,...]
    local: tuple[int,...]
    tie: tuple[int,...]
    expected: np.ndarray

    def __post_init__(self):
        n = len(self.movie)
        if not n or any(type(a) is not tuple or len(a)!=n or
               any(type(i) is not int or i<0 for i in a)
               for a in (self.movie,self.rest,self.local,self.tie)):
            raise ValueError('expected nonempty directory')
        if sorted(self.tie)!=list(range(n)) or len(set(zip(self.movie,self.local)))!=n:
            raise ValueError('duplicate index')
        a = np.asarray(self.expected)
        if a.ndim!=3 or not 1<=a.shape[1]<=32:
            raise ValueError('expected one or more motion hypotheses')
        object.__setattr__(self,'expected',_bounded(a,(n,a.shape[1],4)))


@dataclass(frozen=True)
class Rule:
    feedback: bool = True
    transfer: bool = True
    adjust: bool = True
    contrast: bool = True
    diversify: bool = True
    priority: str = 'shared'
    orientation: str = 'asked'

    def __post_init__(self):
        if (any(type(x) is not bool for x in (self.feedback,self.transfer,
                self.adjust,self.contrast,self.diversify)) or
                self.orientation not in ('asked','blind','wrong') or
                self.priority not in ('shared','each','first','direct')):
            raise ValueError('invalid allocation policy')


def _target(codes):
    codes=tuple(codes)
    if (len(codes) not in (1,2) or any(type(c) is not str or c not in REGIONS for c in codes)
            or len(set(codes))!=len(codes)):
        raise ValueError('expected one or two contact groups')
    return codes


def _limit(budget):
    if type(budget) is not int or not 1<=budget<=32:
        raise ValueError('expected a budget of 1 to 32 photographs')


def _orient(codes,orientation):
    active=np.array([float(c in codes) for c in REGIONS])
    if orientation=='wrong':
        return np.roll(active,1) if len(codes)==1 else 1.-active
    return np.ones(4) if orientation=='blind' else active


class Allocation:
    """Independent per-query state with one outstanding image request.

    Location IDs are directory offsets. Views cost one slot even after a
    missing or invalid read. A missing read must be represented by None.
    """
    def __init__(self,index,codes,*,budget=4,rule=Rule()):
        if not isinstance(index,Directory) or not isinstance(rule,Rule):
            raise ValueError('invalid library request')
        _limit(budget)
        self.index=index
        self.codes=_target(codes)
        self.rule=rule
        self.want=_orient(self.codes,rule.orientation)
        n,e,_=index.expected.shape
        self._stop=min(n,budget)
        self._movie=np.array(index.movie)
        self._rest=np.array(index.rest)
        self._local=np.array(index.local)
        self._tie=np.array(index.tie)
        self._base=index.expected.mean(1)
        self._expert=np.zeros((n,e))
        self._shift=np.zeros((n,4))
        self._strength=np.zeros((n,1))
        self._best=np.zeros(4)
        self._penalty=np.zeros(n)
        self._movies=np.zeros(n,int)
        self._seen=np.zeros(n,bool)
        self._open=None
        self._logs=[]

    def next(self):
        if self._open is not None:
            raise RuntimeError('the preceding observation is still pending')
        if len(self._logs)>=self._stop:
            return None
        rule=self.rule
        weight=np.exp(np.clip(self._expert,-6.,6.))
        weight/=weight.sum(1,keepdims=True)
        a=np.einsum('ne,nej->nj',weight,self.index.expected)
        if rule.adjust:
            a=np.clip(a+self._shift/(1.+self._strength),0.,1.)
        need=self.want*np.maximum(1.-self._best,.02)
        competitors=np.broadcast_to(self._best,(4,4)).copy()
        np.fill_diagonal(competitors,-1.)
        rival=competitors.argmax(1)
        trust=competitors.max(1)
        if rule.priority=='direct':
            value=self._base@self.want
        else:
            contrast=trust*a[:,rival]+(1.-trust)*a.mean(1,keepdims=True)
            rel=a*np.clip(1.+a-contrast,0.,2.) if rule.contrast else a
            benefit=(rel*need)
            value=.7*benefit.max(1)+.3*benefit.sum(1)
            if rule.diversify:
                value*=1.-.40*self._penalty
            if rule.priority=='shared':
                value/=(1.+.10*self._movies)
            if rule.priority in ('first','each'):
                # Give each film at most one chance before a second,
                # where feasible. 'first' stops at one per film.
                untouched=np.logical_and(~self._seen,self._movies==0)
                if rule.priority=='first' and not untouched.any():
                    return None
                if untouched.any():
                    value[~untouched]=-np.inf
        value[self._seen]=-np.inf
        best=float(value.max())
        pick=int(np.argmin(np.where(value==best,self._tie,len(self._tie))))
        if self._seen[pick] or not math.isfinite(best):
            raise RuntimeError('reused a view')
        self._open=dict(site=pick,priority=best,weights=weight[pick].tolist(),
                        strongest=self._best.tolist(),competitors=rival.tolist())
        return pick

    def accept(self,site,observation):
        if type(site) is not int or self._open is None or self._open['site']!=site:
            raise ValueError('unrequested image')
        prob=None if observation is None else _bounded(observation,(4,))
        if prob is not None and prob.sum()>1.000001:
            raise ValueError('include a shared background state')
        self._logs.append(dict(self._open,read=None if prob is None else prob.tolist()))
        self._open=None
        self._seen[site]=True
        film=self._movie==self._movie[site]
        rest=film&(self._rest==self._rest[site])
        self._movies+=film
        gesture=np.exp(-np.sum((self._base-self._base[site])**2,axis=1)/(.30**2*2.))
        age=rest*np.exp(-np.abs(self._local-self._local[site])/4.)
        self._penalty=np.maximum(self._penalty,.50*gesture+.25*age+.25*rest)
        if not self.rule.feedback or prob is None or self.rule.priority=='direct':
            return
        self._best=np.maximum(self._best,prob)
        row=self.index.expected[site]
        fit=-(row.max(1)-prob.sum())**2+(row-row.mean(1,keepdims=True))@prob
        scope=(.60*gesture+.40*age)*np.where(rest,1.,.35 if self.rule.transfer else 0.)
        self._expert+=scope[:,None]*(fit-fit.mean())[None]*3.
        # Apply the residual locally. Across clips only the relative preference
        # of the motion experts transfers, never the appearance of an object.
        local=age*gesture
        self._shift+=.5*local[:,None]*(prob-self._base[site])
        self._strength+=local[:,None]

    def log(self):
        from copy import deepcopy
        return deepcopy(self._logs)


def review(answers,codes,check):
    """No receipt may nominate a picture absent from the acquisition log."""
    codes=_target(codes)
    if type(answers) is not dict or not callable(check) or any(
            type(i) is not int or i<0 for i in answers):
        raise ValueError('invalid paid evidence')
    viewed={i:_response(x,4)for i,x in answers.items()}
    out,checks={},[]
    for code in codes:
        j=REGIONS.index(code)
        matches={i:x[j] for i,x in viewed.items() if x is not None and _winner(x,j)}
        if not matches:
            out[code]=dict(reason='no_support',site=None)
            continue
        top=max(matches.values())
        leaders=[i for i,v in matches.items() if v==top]
        if len(leaders)!=1:
            out[code]=dict(reason='tie',site=None)
            continue
        i=leaders[0]
        pair=_response(check(i,code),2)
        checks.append(dict(site=i,code=code,margins=pair))
        margin=None if pair is None else .5*pair[0]+.5*pair[1]
        ok=margin is not None and margin>0
        out[code]=dict(reason=('candidate' if ok else 'missing' if margin is None else 'rejected'),
                      site=i if ok else None,proposed=i,margin=top,binary=margin)
    return out,checks


def search(index,codes,read,check,*,budget=4,rule=Rule()):
    policy=Allocation(index,codes,budget=budget,rule=rule)
    if not callable(read) or not callable(check):
        raise ValueError('callbacks required')
    scores={}
    while (i:=policy.next()) is not None:
        row=_response(read(i),4)
        scores[i]=row
        policy.accept(i,None if row is None else with_none(row))
    answers,checks=review(scores,policy.codes,check)
    visits=policy.log()
    for u in visits:
        u['margins']=scores[u['site']]
    return dict(budget=budget,visits=visits,checks=checks,answers=answers)
