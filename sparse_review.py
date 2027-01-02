"""Allocate language calls across the *whole* set of clips of one person.

Address selection sees descriptors, a relation score predicted from past
joints, and a proposed interval for each picture. It has no access to the
unread language scores. Retrieval can only nominate a paid address.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Point:
    file: str
    time: int
    start: int | None
    visual: float
    relation: float | None

    def __post_init__(self):
        if (type(self.file) is not str or not self.file.strip() or
                type(self.time) is not int or self.time<0 or
                self.start is not None and
                (type(self.start) is not int or not 0<=self.start<=self.time)):
            raise ValueError('invalid address or proposed interval')
        for v in (self.visual,self.relation if self.relation is not None else 0):
            if type(v) not in (float,int) or not isfinite(v):
                raise ValueError('nonfinite prior')

    @property
    def key(self):
        return self.file,self.time


def _percentile(x):
    """Midrank with an explicit neutral value for missing relations."""
    x=np.asarray(x,dtype=float)
    out=np.full(x.shape,.5)
    take=np.isfinite(x)
    a=x[take]
    if len(a)>1:
        _,idx,n=np.unique(a,return_inverse=True,return_counts=True)
        out[take]=((np.cumsum(n)-.5*(n+1))/(len(a)-1))[idx]
    return out


class Route:
    """Immutable address order and first-round observations determine round two.

    The same instance can be used to replay different feedback or budgets.
    Input rows and descriptors must be matched by the caller before use.
    A None start means the time is outside any proposed interval.
    """
    def __init__(self,points,descriptors,*,prior='both',spread='gap',inside=True):
        self.items=tuple(points)
        if (not self.items or not all(isinstance(p,Point) for p in self.items)
                or len({p.key for p in self.items})!=len(self.items)
                or prior not in ('both','visual','relation')
                or spread not in ('gap','file','near','none') or type(inside) is not bool):
            raise ValueError('invalid routing configuration')
        z=np.asarray(descriptors)
        if (z.ndim!=2 or len(z)!=len(self.items) or not z.shape[1]
                or z.dtype.kind not in 'fiu' or not np.isfinite(z).all()):
            raise ValueError('invalid descriptor matrix')
        z=z.astype(np.float32,copy=True)
        norms=np.linalg.norm(z,axis=1,keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms<=0):
            raise ValueError('need nonzero descriptors')
        self._z=z/norms
        self._z.flags.writeable=False
        self._spread=spread
        self._prior=prior
        coin=lambda p: sha256((p.file+'\0'+str(p.time)).encode()).digest()
        order=sorted(range(len(self.items)),key=lambda i:(coin(self.items[i]),self.items[i].key))
        self._coin=np.argsort(np.asarray(order))
        self._tier=np.array([int(inside and p.start is None) for p in self.items])
        v=_percentile([p.visual for p in self.items])
        self._r=_percentile([p.relation for p in self.items])
        self._base={'both':.5*(v+self._r),'visual':v,'relation':self._r}[prior]

    def _plan(self,count,scores,seen):
        n=len(self.items)
        if type(count) is not int or not 0<=count<=n-len(seen):
            raise ValueError('invalid count')
        if not count:
            return ()
        if count==n and not seen:
            return tuple(range(n))
        order=np.lexsort((self._coin,-scores,self._tier))
        used=set(seen)
        todo=[int(i) for i in order if i not in used]
        if self._spread=='none':
            return tuple(todo[:count])
        chosen=[]
        def record(i):
            p=self.items[i]
            return (p.file,p.start) if self._spread=='gap' else p.file
        groups={record(i) for i in used}
        addresses={self.items[i].key for i in used}
        # Always spend an in-interval slot before leaving the intervals.
        for tier in (0,1):
            order0=[i for i in todo if self._tier[i]==tier]
            for state in (0,1,2):
                if state==0 and self._spread=='near':
                    continue
                for i in order0:
                    if i in used:
                        continue
                    p=self.items[i]
                    if state==0 and record(i) in groups:
                        continue
                    if state==1 and any((p.file,p.time+d) in addresses for d in (-1,1)):
                        continue
                    chosen.append(i)
                    used.add(i)
                    groups.add(record(i))
                    addresses.add(p.key)
                    if len(chosen)==count:
                        return tuple(chosen)
        raise AssertionError('sampling failed')

    def first(self,count):
        return self._plan(count,self._base,())

    def next(self,first,votes,count):
        """One signed vote per first-round call. Zero means inconclusive.

        Mean similarity to supporters minus mean similarity to distractors.
        Each class has unit weight even when negatives outnumber positives.
        """
        first=tuple(first)
        votes=tuple(votes)
        if (any(type(i) is not int for i in first) or first!=self.first(len(first))
                or len(votes)!=len(first) or any(type(s) is not int or s not in (-1,0,1)
                                                for s in votes)):
            raise ValueError('feedback is not aligned with the first round')
        if not any(votes):
            return self._plan(count,self._base,first)
        idx=np.array(first)
        # One relation coordinate is deliberately used for both groups.
        delta=np.zeros(len(self.items))
        for sign in (-1,1):
            which=idx[np.array(votes)==sign]
            if not len(which):
                continue
            if self._prior!='relation':
                center=self._z[which].mean(axis=0,dtype=np.float64)
                delta+=sign*.5*(1+np.einsum('ij,j->i',self._z,center))
            if self._prior!='visual':
                delta+=sign*(1-np.abs(self._r[:,None]-self._r[which]).mean(axis=1))
        return self._plan(count,(self._base+_percentile(delta))*.5,first)

    def visit(self,read,limit):
        """Call read(file,time) once per selected point, in two rounds.

        Return only paid addresses, scores and the split. No propagation of
        positive scores to an unvisited time. Empty or negative votes still cost.
        """
        if type(limit) is not int or limit<0:
            raise ValueError('negative or non-integral budget')
        n=min(limit,len(self.items))
        batch=self.first((n+1)//2)
        out={}
        def go(indices):
            for i in indices:
                key=self.items[i].key
                x=read(*key)
                if type(x) not in (float,int) or not isfinite(x):
                    raise ValueError('reader must supply a finite signed score')
                out[key]=x
        go(batch)
        flags=[int(x>0)-int(x<0) for x in out.values()]
        go(self.next(batch,flags,n-len(batch)))
        return out,len(batch)
