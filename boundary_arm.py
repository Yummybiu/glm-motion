"""Allocate the second image to an action or to a boundary of *that* action.

Preview signals are already indexed. No ground truth or photograph is an
input to the planner. A plan for a second request depends only on the first
response and must be fixed before asking its second question.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import tanh, isfinite
from statistics import median
import numpy as np
from event_dispute import Index, Search, Read, Query


def configuration(xy):
    """Body relative arm features. No pixels, camera location or time."""
    p=np.asarray(xy,dtype=np.float64)
    if p.ndim!=3 or p.shape[1:]!=(17,2) or not np.isfinite(p).all():
        raise ValueError('need a finite sequence of 17 joints')
    shoulder=p[:,5:7]
    hip=p[:,11:13]
    arm=p[:,7:11]
    base=np.linalg.norm(shoulder.mean(1)-hip.mean(1),axis=1).clip(min=30)
    elbow=(arm[:,:2]-shoulder).reshape(len(p),4)
    wrist=(arm[:,2:]-shoulder).reshape(len(p),4)
    height=(arm[:,2:,1]-hip[:,:,1])
    width=np.linalg.norm(arm[:,2]-arm[:,3],axis=1)[:,None]
    return np.column_stack((elbow,wrist,height,width))/base[:,None]


def transfer(features,available,index,end):
    """Which pose resembles the person's other positions with a grip?

    A local nearest-neighbour comparison using signed previews. Neighbours
    are from this recording, excluding the two-second region on either side.
    """
    if not isinstance(index,Index) or type(end) is not int or not 0<=end<=len(index.grip):
        raise ValueError('wrong recording horizon')
    f=np.asarray(features,dtype=np.float64)
    seen=np.asarray(available)
    n=len(index.grip)
    if f.shape!=(n,11) or not np.isfinite(f).all() or seen.dtype!=bool or seen.shape!=(n,):
        raise ValueError('invalid motion descriptor')
    people=np.zeros(n,dtype=bool)
    people[list(index.valid)]=True
    g=np.sign(index.grip)
    fit=people & seen & (g==np.sign(index.visual)) & (np.arange(n)<end)
    a=np.flatnonzero(fit&(g>0))
    b=np.flatnonzero(fit&(g<0))
    out=[0.]*n
    if not len(a) or not len(b):return tuple(out)
    def distance(which):
        t=np.arange(end)[:,None]
        # Direct differences avoid cancellation for static or repeated poses.
        d=np.linalg.norm(f[which]-f[:end,None],axis=-1)
        d[np.abs(t-which)<=2]=np.inf
        take=min(3,len(which))
        z=np.partition(d,take-1,axis=1)[:,:take]
        use=np.isfinite(z)
        return np.where(use,z,0.).sum(1)/use.sum(1).clip(min=1),use.any(1)
    u,k=distance(a)
    v,l=distance(b)
    score=np.where(k&l&seen[:end],(v-u)/(u+v+1.e-6),0.)
    out[:end]=score.tolist()
    return tuple(out)


@dataclass(frozen=True)
class Case:
    tick: int
    direction: int
    kind: str
    base: float
    old: tuple|None
    after: tuple|None

    def __post_init__(self):
        if (type(self.tick) is not int or self.tick<0
                or type(self.direction) is not int or abs(self.direction)!=1
                or self.kind not in ('restore','trim','extend','remove')
                or type(self.base) not in (int,float) or not isfinite(self.base)):
            raise ValueError('invalid competing explanation')


def _at(spans,t,end):
    return next((w for w in spans if w[1]<=t<=w[2] and w[3]<=end),None)


def _edits(index,row):
    if row.held==0:return ()
    i=row.tick
    if row.held>0 and index.lock[i] or row.held<0 and index.grip[i]<0:return ()
    return ((i,row.held),)


class Boundaries:
    def __init__(self,index,search=None):
        if not isinstance(index,Index) or search is not None and (
                not isinstance(search,Search) or search.index!=index):
            raise ValueError('index mismatch')
        self.index=index
        self.search=search or Search(index)
        self.preview=tuple(tuple(tanh(x/max(1e-6,d)) for x in a)
                 for a in (index.grip,index.visual) for d in (median(map(abs,a)),))

    def cases(self,question,first):
        """Enumerate both signs even if both cheap systems initially agree."""
        if (not isinstance(question,Query) or not isinstance(first,Read)
                or question.claim!=first.claim or len(question.score)!=len(self.index.grip)
                or first.tick not in self.index.valid or first.tick>=question.end):
            raise ValueError('first observation outside question')
        g=self.index.grip
        edits=_edits(self.index,first)
        t=first.tick
        end=question.end
        old=_at(self.search.route(edits),t,end)
        out=[]
        for i in self.index.valid:
            if i>=end or i==t:continue
            for sign in (1,-1):
                change=_edits(self.index,Read(i,question.claim,None,sign))
                if not change:continue
                new=_at(self.search.route(edits+change),t,end)
                if old==new:continue
                if old is None:
                    kind='restore';impact=1.
                elif new is None:
                    kind='remove';impact=-.4
                else:
                    shrinks=(sum(new[:2])>sum(old[:2]) or sum(new[2:])<sum(old[2:]))
                    kind='trim' if shrinks else 'extend'
                    delta=max(abs(sum(new[:2])-sum(old[:2])),abs(sum(new[2:])-sum(old[2:])))
                    impact=min(delta/6.,1.)*.3+(.25 if shrinks else -.10)
                # Prefer short corrections if the original index has support
                # on the outer side. A distant interruption still gets a turn.
                side=1 if i>t else -1
                follows=[j for j in (i+side,i+2*side)if 0<=j<end]
                backed=sum(g[j]*sign>0 for j in follows)*.12
                edge=0 if old is None else .25/(1+min(abs(i-j)for j in old))
                thumb=max(sign*u[i]for u in self.preview)
                base=thumb+backed+impact+edge
                out.append(Case(i,sign,kind,base,old,new))
        return tuple(out)


def decide(cases,motion,tiebreak,*,mode='full'):
    cases=tuple(cases)
    if (mode not in ('full','none','invert','only','without_trim','agree')
            or any(not isinstance(c,Case) or c.tick not in tiebreak or c.tick>=len(motion)
                   or type(motion[c.tick]) not in (float,int)
                   or not isfinite(motion[c.tick]) or abs(motion[c.tick])>1. for c in cases)):
        raise ValueError('invalid motion or tie break')
    def key(c):
        prior=motion[c.tick]*c.direction
        base=0. if mode=='only' else c.base
        return (base+dict(none=0.,invert=-1.,only=1.).get(mode,1.)*prior,tiebreak[c.tick],c.direction)
    return max((c for c in cases if (mode!='without_trim' or c.kind!='trim')
               and (mode!='agree' or c.direction*motion[c.tick]>=0)),key=key,default=None)
