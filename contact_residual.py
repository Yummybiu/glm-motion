"""Reference-only comparisons at the question mark, before answer options.

Keep one sign per (reference picture, role). +1 means visible contact, -1
means clear absence and 0 means unjudged or occluded. An example can be
positive for two regions. The query person must be excluded before centering.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


VARIANTS = ('residual', 'direct', 'average', 'other', 'cross', 'shift', 'remainder', 'image')
GROUPS = ('all', 'background', 'rival')


def _features(x):
    a = np.asarray(x)
    if (a.ndim not in (2,3) or (a.ndim==3 and a.shape[1]!=4) or not len(a)
            or not a.shape[-1] or a.dtype.kind!='f' or not np.isfinite(a).all()
            or float(np.max(np.abs(a)))>1.e7):
        raise ValueError('expected finite [photos,4,width] hidden states or [photos,width] visual vectors')
    return a.astype(np.float32,copy=False)


def _unit(a):
    s = np.linalg.norm(a,axis=-1,keepdims=True)
    if not np.isfinite(s).all() or np.any(s<1.e-10):
        raise ValueError('empty or invalid representation')
    return a/s


def _ids(a,n):
    t = np.asarray(a)
    if t.dtype.kind not in 'iu' or t.shape!=(n,) or np.any(t<0):
        raise ValueError('one nonnegative person index per photo')
    return t


def _vector(x, key, j, baseline, source, average):
    if key=='image':
        return x
    if key=='direct' or (key=='cross' and source):
        return x[:,j]
    if key=='average':
        return average
    if key in ('other','cross'):
        return x[:,(j+1)%4]
    if key=='remainder':
        return x[:,j] - average
    if key=='shift':
        j = (j+1)%4
    return (x[:,j] - average) - baseline[j]


def _mean_best(sim, k):
    if sim.shape[1]<k:
        raise ValueError('insufficient reference examples in this stratum')
    return np.sort(np.partition(sim,-k,axis=1)[:,-k:],axis=1).mean(1,dtype=float)


@dataclass(frozen=True)
class Comparison:
    all: np.ndarray
    background: np.ndarray
    rival: np.ndarray

    def __post_init__(self):
        match = None
        for key in GROUPS:
            a = np.asarray(getattr(self,key))
            if (a.ndim!=2 or a.shape[1]!=4 or not len(a) or a.dtype.kind!='f'
                    or not np.isfinite(a).all() or (match is not None and a.shape!=match)):
                raise ValueError('one finite four-region vector per picture')
            match = a.shape
            z = np.array(a,dtype=float,copy=True)
            z.setflags(write=False)
            object.__setattr__(self,key,z)

    def conservative(self):
        return np.minimum(self.rival,self.background)


class Gallery:
    """Create one gallery per excluded set, strictly before taking any averages."""

    def __init__(self, features, signs, people, *, exclude, neighbors=3):
        data = _features(features)
        actors = _ids(people,len(data))
        labels = np.asarray(signs)
        if (labels.shape!=(len(data),4) or labels.dtype.kind not in 'iu'
                or not np.isin(labels,(-1,0,1)).all()):
            raise ValueError('invalid signed reference table')
        if type(neighbors) is not int or neighbors<1:
            raise ValueError('positive neighbor count required')
        if not isinstance(exclude,(list,tuple)) or not exclude:
            raise ValueError('provide the query person explicitly')
        held = _ids(exclude,len(exclude))
        keep = ~np.isin(actors,held)
        if keep.sum()<2*neighbors:
            raise ValueError('reference set is too small')
        self.held = tuple(map(int,held))
        self.actors = actors[keep]
        self.data = data[keep]
        self.signs = labels[keep]
        self.k = neighbors
        self.mean = self.data.mean(1) if self.data.ndim==3 else None
        self.baseline = ((self.data-self.mean[:,None]).mean(0)
                         if self.data.ndim==3 else None)
        for t in (self.actors,self.data,self.signs,self.mean,self.baseline):
            if t is not None:
                t.setflags(write=False)

    def groups(self, j):
        if type(j) is not int or j not in range(4):
            raise ValueError('bad role')
        a = self.signs
        neg = a[:,j]<0
        return (a[:,j]>0,neg,(a<0).all(1),neg & (a>0).any(1))

    def compare(self, query, *, person, variant='residual'):
        if type(person) is not int or person not in self.held:
            raise ValueError('query user was not excluded')
        if type(variant) is not str or variant not in VARIANTS:
            raise ValueError('unknown readout')
        y = _features(query)
        if self.data.shape[1:]!=y.shape[1:] or (variant=='image')!=(y.ndim==2):
            raise ValueError('incompatible query or readout')
        avg = y.mean(1) if y.ndim==3 else None
        result = np.empty((3,len(y),4),dtype=float)
        for j in range(4):
            test = _unit(_vector(y,variant,j,self.baseline,False,avg))
            ref = _unit(_vector(self.data,variant,j,self.baseline,True,self.mean))
            groups = self.groups(j)
            if min(int(g.sum()) for g in groups)<self.k:
                raise ValueError('insufficient gallery diversity')
            for i in range(0,len(y),256):
                sim = test[i:i+256]@ref.T
                pos = _mean_best(sim[:,groups[0]],self.k)
                for k,mask in enumerate(groups[1:]):
                    result[k,i:i+len(sim),j] = pos - _mean_best(sim[:,mask],self.k)
        return Comparison(*result)
