"""Budgeted search for evidence against uninterrupted possession or rest.

This module never scans the video. The caller supplies motion forecasts, a
fixed grid inside an already proposed interval, and an observation callback.
One charge = both wrist patches from ONE instant. The endpoint controls cost
two extra such instants and are supplied separately.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np


def _finite(x, shape):
    a = np.asarray(x)
    if a.shape!=shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'expected finite numeric array of shape {shape}')
    return a.astype(np.float64,copy=True)


def normalized(pose):
    """COCO xy per predicted instant in camera coordinates, y increasing down."""
    p = np.asarray(pose)
    if p.ndim!=3:
        raise ValueError('need an interval of 2D joints')
    x = _finite(p,(len(p),17,2))
    if len(x)<3:
        raise ValueError('no internal steps')
    hip = x[:,11:13].mean(1)
    scale = np.linalg.norm(x[:,5:7].mean(1)-hip,axis=1).clip(min=15.)
    z = (x[:,5:13]-hip[:,None])/scale[:,None,None]
    if not np.isfinite(z).all():
        raise ValueError('out of range joint coordinates')
    return z.reshape(len(x),16)


def priorities(pose, *, criterion='deviation'):
    z = normalized(pose)
    if criterion=='deviation':
        distance = np.minimum(np.linalg.norm(z[1:-1]-z[0],axis=1),
                              np.linalg.norm(z[1:-1]-z[-1],axis=1))
    elif criterion=='low_wrists':
        distance = z[1:-1,[9,11]].mean(1)
    else:
        raise ValueError('unknown criterion')
    return distance,z[1:-1].copy()


@dataclass(frozen=True)
class Evidence:
    """Positive signed support is for the requested interruption, in either direction."""
    support: float
    near: bool

    def __post_init__(self):
        if (type(self.support) not in (int,float) or not math.isfinite(self.support)
                or type(self.near) is not bool):
            raise ValueError('need a finite, directed support and a Boolean revisit decision')


def verdict(grip, visible, goal):
    """Signed yes minus no, two hands by two answer orders. Zero = no vote.

    This version requires two actual wrist observations, including to disprove
    a grip. Missing hands must be handled explicitly by the caller.
    """
    g = _finite(grip,(2,2))
    v = _finite(visible,(2,2))
    if goal not in ('regrip','release'):
        raise ValueError('unknown change')
    support = g.min(1).max() if goal=='regrip' else (-g).min()
    ambiguous = (g.min(1).max()<=0 and (-g).min()<=0)
    near = support>0 or ambiguous and v.min(1).max()>0
    return Evidence(float(support),bool(near))


def next_slots(priority, features, history, near):
    """One deterministic step, optionally vectorized over independent intervals.

    Internal columns are zero-based. Only already-paid outcomes may affect near.
    The basis, ranking and tie handling are identical for either question.
    """
    p = np.asarray(priority)
    if p.ndim!=2 or p.shape[0]<1 or p.shape[1]<1:
        raise ValueError('empty or invalid priority array')
    n,m = p.shape
    p = _finite(p,(n,m))
    z = np.asarray(features)
    if z.ndim!=3 or not z.shape[2]:
        raise ValueError('need a pose vector for each interior instant')
    z = _finite(z,(n,m,z.shape[2]))
    past,local = np.asarray(history),np.asarray(near)
    if (past.ndim!=2 or past.dtype.kind not in 'iu' or past.shape[0]!=n or past.shape[1]>=m
            or np.any(past<0) or np.any(past>=m)
            or np.any(np.diff(np.sort(past,axis=1),axis=1)==0)
            or local.shape!=(n,) or local.dtype.kind!='b'):
        raise ValueError('invalid, repeated or exhausted observation history')
    if not past.shape[1]:
        if local.any():
            raise ValueError('need a previous observation for local search')
        return p.argmax(1)
    rows = np.arange(n)
    v = p-p.min(1,keepdims=True)
    time = np.arange(m)[None]
    radius = .25*(m+1)
    gap = abs(time[:,None]-past[:,:,None].astype(np.int64)).min(1)
    score = v*np.minimum(1.,gap/radius)
    if local.any():
        j = rows[local]
        f = z[local]
        d = np.linalg.norm(f-z[j,past[j,-1],None],axis=-1)
        d0 = np.median(d,axis=1,keepdims=True).clip(min=1e-8)
        dt = (time-past[j,-1,None].astype(np.int64))/radius
        score[j] = v[j]/(1.+dt*dt+(d/d0)**2)
    if not np.isfinite(score).all():
        raise ValueError('priority overflow')
    score[rows[:,None],past] = -np.inf
    return score.argmax(1)


def search(pose, observe:Callable[[int],Evidence], *, budget=2, criterion='deviation',
           endpoints=None, policy='feedback'):
    """Request a strict subset of the available moments before choosing a witness.

    Internal offsets are in 1..len(pose)-2. Returns evidence to review, never a
    certificate that no interruption occurred between samples. If the callback
    cannot obtain an observation it should abort, not silently use a negative.
    """
    if not callable(observe) or policy not in ('feedback','explore','near'):
        raise ValueError('unknown observer or policy')
    p,z = priorities(pose,criterion=criterion)
    if type(budget) is not int or not 1<=budget<=len(p):
        raise ValueError('invalid number of observations')
    controls = [] if endpoints is None else _finite(endpoints,(2,)).tolist()
    floor = max([0.,*controls])
    history = []
    trace = []
    local = False
    for _ in range(budget):
        col = int(next_slots(p[None],z[None],np.array([history],dtype=int),[local])[0])
        view = observe(col+1)
        if not isinstance(view,Evidence):
            raise ValueError('invalid observation')
        history.append(col)
        trace.append(dict(offset=col+1,action='near' if local else 'explore',
                          support=view.support,near=view.near))
        local = view.near if policy=='feedback' else policy=='near'
    best = min(trace,key=lambda row:(-row['support'],row['offset']))
    ok = best['support']>floor
    return dict(internal=len(trace),external=len(controls),endpoints=controls,threshold=floor,
                trace=trace,offset=best['offset'] if ok else None,
                status='possible_interruption' if ok else 'insufficient_evidence')
