"""Allocate a fixed number of *additional* wrist judgements to an offline clip.

Simulate the effect of clamping each uncertain grip. A forecast only
weights the affected opportunities. It cannot certify any contact. The
first stage uses two signed cheap scores and no future GLM output. All
samples are exactly one second apart. Use short clips, not entire days.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median

import numpy as np

from target_revisit import proximity


MAX_POINTS = 1024
POLICIES = ('impact','uncertainty','clock','edges','ambiguous','disagree',
            'velocity','swing','motion','adjacent','raw','no_motion','impact_only')


def _numbers(values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError('incompatible or nonfinite features')
    z = a.astype(float,copy=True)
    if not np.isfinite(z).all() or np.max(np.abs(z))>1.e6:
        raise ValueError('check dimensions and scale')
    return z


def _scores(first,second):
    n = len(first)
    if not 2 <= n <= MAX_POINTS:
        raise ValueError('use a clip with two to 1024 observations')
    x = _numbers(first,(n,))
    y = _numbers(second,(n,))
    return x,y,.5*(x+y)


def _base_scale(v):
    scale = max(1.e-6, float(median(np.abs(v))))
    return scale, v>2*scale


def _step(v):
    # Largest change against either neighbor. Both CV frames are already indexed.
    d = np.abs(np.diff(v))
    return np.maximum(np.r_[d,0.],np.r_[0.,d])


def cues(forecasts, *, role=None, known=None):
    """Return bounded head opportunity and hand-motion weights.

    Forecasts are [time, expert, COCO joint, xy], in 640x360 coordinates.
    Missing histories never contribute a pose-based opportunity.
    """
    if role is not None and (type(role) is not int or not 0 <= role < 4):
        raise ValueError('role must be a region index')
    b = np.asarray(forecasts)
    if b.ndim!=4 or b.shape[2:]!=(17,2) or not 2<=len(b)<=MAX_POINTS or not 1<=b.shape[1]<=32:
        raise ValueError('expected dense pose hypotheses')
    z = _numbers(b,b.shape)
    n = len(b)
    if known is None:
        known = np.ones(n,bool)
    visible = np.asarray(known)
    if visible.dtype.kind!='b' or visible.shape!=(n,):
        raise ValueError('invalid history availability')
    d = proximity(z.reshape(-1,17,2))[0].reshape(n,-1,4)
    goal = np.exp(-(d.min(-1) if role is None else d[:,:,role])/.22).mean(1)
    hip = z[:,:,11:13].mean(2)
    scale = np.linalg.norm(z[:,:,5:7].mean(2)-hip,axis=-1).clip(15.)
    hand = (z[:,:,9:11]-hip[:,:,None])/scale[:,:,None,None]
    f = np.stack([hand[:,:,:,1],np.linalg.norm(hand,axis=-1)],-1)
    change = np.linalg.norm(np.diff(f,axis=0),axis=-1).max(2).mean(1)
    change *= visible[1:] & visible[:-1]
    mobile = np.maximum(np.r_[change,0.],np.r_[0.,change])
    low = np.clip(.5+hand[:,:,:,1].max(2).mean(1),0.,1.)
    activity = .5*(1.-np.exp(-mobile))+.5*low
    return np.where(visible,goal,0.),np.where(visible,activity,0.)


def _paths(v):
    """Vectorized max-sum inference, under both states at every time.

    Row zero is the untouched path. Row 1+i enforces held at i.
    Row 1+n+i enforces free at i, overriding the old lock only there.
    The original emission scale is held fixed across all interventions.
    """
    n = len(v)
    scale,lock = _base_scale(v)
    m = 2*n+1
    a = np.zeros(m)
    b = np.zeros(m)
    back = np.empty((n,m,2),bool)
    for i,score in enumerate(v):
        q = math.tanh(float(score)/scale)*.5
        back[i,:,0] = b-2. > a
        back[i,:,1] = a-2. <= b
        a,b = np.maximum(a,b-2.)-q, np.maximum(b,a-2.)+q
        if lock[i]:
            normal = a[1+n+i]
            a[:] = -np.inf
            a[1+n+i] = normal
        a[1+i] = b[1+n+i] = -np.inf
    scores = np.maximum(a,b)
    if not np.isfinite(scores).all():
        raise ValueError('no valid motion path')
    path = np.empty((m,n),bool)
    path[:,-1] = b>a
    for i in range(n-1,0,-1):
        path[:,i-1] = np.where(path[:,i],back[i,:,1],back[i,:,0])
    return path,scores


def _bounds(path,sign):
    """Conservative proxy for coverage by a held/free/held interval.

    Raw positives suppressed by the path stay visible as conflicts in the
    final index. This proxy measures sensitivity, never the final answer.
    """
    n = len(sign)
    order = np.arange(n)
    g = np.broadcast_to(sign,(len(path),n)).copy()
    g[1+order,order] = 1
    g[n+1+order,order] = -1
    start = np.maximum.accumulate(np.where(path,order,-1),axis=1)
    end = np.minimum.accumulate(np.where(path,order,n)[:,::-1],axis=1)[:,::-1]
    recent = np.maximum.accumulate(np.where((g==0)|path,order,-1),axis=1)
    next_one = np.minimum.accumulate(np.where((g==0)|path,order,n)[:,::-1],axis=1)[:,::-1]
    valid = ((start>=0)&(end<n)&~path&(start==recent)&(end==next_one)&
             (np.take_along_axis(g,start.clip(min=0),axis=1)>0)&
             (np.take_along_axis(g,end.clip(max=n-1),axis=1)>0))
    return start,end,valid


def _effects(path,sign):
    n = len(sign)
    a,b,w = _bounds(path,sign)
    left,right = slice(1,n+1),slice(n+1,None)
    shift = np.minimum(1.,np.maximum(abs(a[left]-a[right]),abs(b[left]-b[right]))/3.)
    return np.where(w[left]!=w[right],1.,shift*(w[left]&w[right]))


def _consequence(effect, supported):
    # Cap long-interval influence. A boundary 100s away can still change
    # the answer if a request is grounded in this very interval.
    x = effect*supported
    return .5*(x.max(1)+1.-np.exp(-x.sum(1)/4.))


def _unit(a):
    s = np.max(a)
    if not s:
        return np.zeros_like(a,dtype=float)
    return a/s


def _kernel(n, ids):
    if not len(ids):
        return np.zeros(n)
    d = np.min(np.abs(np.arange(n)[:,None]-np.asarray(ids)),axis=1)
    return np.clip(1.-d/4.,0.,1.)


def priorities(first,second,opportunity,activity):
    """Offline selection uses only low-cost scores and motion hypotheses."""
    x,y,v = _scores(first,second)
    n = len(x)
    w = _numbers(opportunity,(n,))
    a = _numbers(activity,(n,))
    if np.any((w<0)|(w>1)|(a<0)|(a>1)):
        raise ValueError('unbounded target values')
    scale,_ = _base_scale(v)
    path,score = _paths(v)
    yes = score[1:n+1]
    no = score[n+1:]
    swing = np.exp(-abs(yes-no)/2.)
    effect = _effects(path,np.sign(v))
    uniform = _consequence(effect,np.ones(n))
    impact = _consequence(effect,.15+.85*w)
    switches = np.flatnonzero(path[0,1:]!=path[0,:-1])
    edges = _kernel(n,np.r_[switches,switches+1])
    near = _kernel(n,np.flatnonzero(_step(np.sign(v))))
    uncertain = .5*edges+.5*swing
    disagreement = (x>0)!=(y>0)
    weak = np.exp(-abs(v/scale))
    doubt = .5*weak+.5*disagreement
    return dict(impact=.4*impact+.25*uncertain+.2*doubt+.15*a,
                no_motion=.4*uniform+.25*uncertain+.2*doubt,
                impact_only=impact,uncertainty=uncertain,edges=edges,ambiguous=weak,
                disagree=disagreement+.2*weak,velocity=_unit(_step(v)),swing=swing,
                motion=a,adjacent=near,raw=doubt)


def select(values, count, *, spread=True):
    """Select without replacement. Discount, but never suppress, nearby alternatives."""
    n = len(values)
    if (type(count) is not int or type(spread) is not bool or not 0<=count<=n
            or not 2<=n<=MAX_POINTS):
        raise ValueError('check quota')
    x = _numbers(values,(n,))
    if np.any(x<0):
        raise ValueError('unsigned priorities required')
    d = np.ones(n)
    out = []
    for _ in range(count):
        i = int(np.argmax(d*x if not out else np.where(d<0,-np.inf,d*x)))
        out.append(i)
        if spread:
            for j in range(max(0,i-3),min(n,i+4)):
                d[j] = min(d[j],.5+.125*abs(i-j))
        d[i] = -1.
    return tuple(out)


def grid(n,count):
    if (type(count) is not int or type(n) is not int or not 2<=n<=MAX_POINTS
            or not 0<=count<=n):
        raise ValueError('check quota')
    return tuple((2*i+1)*n//(2*count) for i in range(count))


@dataclass(frozen=True)
class Wrist:
    left: tuple[float,float] | None
    right: tuple[float,float] | None

    def __post_init__(self):
        for v in (self.left,self.right):
            if v is not None and (type(v) is not tuple or len(v)!=2 or
                    not all(type(s) in (float,int) and -1.e6<=s<=1.e6 for s in v)):
                raise ValueError('invalid two-order judgement')

    @property
    def held(self):
        return any(v and min(v)>0 for v in (self.left,self.right))

    @property
    def free(self):
        return all(v and max(v)<0 for v in (self.left,self.right))

    @property
    def score(self):
        v = [sum(t)/2 for t in (self.left,self.right) if t]
        return max(v,default=0.) if len(v)==2 or self.held else 0.


def amend(first,second,chosen,read,*,policy='guard'):
    """Read only the listed positions. Log every sign disagreement.

    The output may be used for candidate retrieval only. A changed sign
    or lock must never be treated as proof of continuous inactivity.
    """
    x,y,v = _scores(first,second)
    n = len(v)
    if (not callable(read) or type(chosen) not in (tuple,list)
            or not all(type(i) is int and 0<=i<n for i in chosen)
            or len(set(chosen))!=len(chosen)
            or policy not in ('guard','replace','agreement','positive','observe')):
        raise ValueError('invalid wrist request')
    scale,lock = _base_scale(v)
    original = v.copy()
    actions = []
    for i in chosen:
        e = read(i)
        if not isinstance(e,Wrist):
            raise ValueError('expected a wrist judgement')
        positive,negative = bool(e.held),bool(e.free)
        state = 1 if positive else -1 if negative else 0
        old = float(original[i])
        conflict = ((old>0 and e.score<0) or (old<0 and e.score>0))
        around = original[max(0,i-3):i+4]
        unsupported = x[i]<0 and y[i]<0 and not (around>0).any()
        opposed = positive and unsupported or negative and lock[i]
        if (policy=='replace' or policy=='agreement' and state or
                policy=='positive' and positive or policy=='guard' and state and not opposed):
            # A fixed external scale. Never normalize by unobserved GLM judgements.
            v[i] = e.score*scale/9.
            lock[i] = positive
        actions.append(dict(index=i,left=e.left,right=e.right,prior=old,
            score=e.score,decision=state,conflict=conflict,opposed=bool(opposed),
            value=float(v[i]),locked=bool(lock[i])))
    return v,lock,actions
