"""Question-conditioned observation selection from a sparse pose index.

An opportunity is a bounded pose score. A readout can modify the priority of
similar positions but cannot turn one of them into a verified answer.
Positions are independent of frame rate. Times below are in seconds.
"""
from dataclasses import dataclass
import math
import numpy as np


def _finite(values):
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError('non-finite input')
    return data


def _bounded(values, shape):
    data = _finite(values)
    if data.shape != shape or np.any((data < 0) | (data > 1)):
        raise ValueError('invalid shape or values outside [0,1]')
    return data.copy()


def proximity(poses):
    """COCO-17 pixels to four contact *proposals*. No contact labels."""
    x = _finite(poses)
    if x.ndim != 3 or x.shape[1:] != (17,2) or not len(x):
        raise ValueError('expected nonempty COCO-17 pixel coordinates')
    face = x[:,:5]
    ears = face[:,3:5]
    nose = face[:,0]
    middle = face[:,1:3].mean(1)
    scale = np.linalg.norm((x[:,5:7]-x[:,11:13]).mean(1),axis=1).clip(15)
    up = scale[:,None]*np.array([[0.,1.]])
    regions = [
        np.concatenate([(middle-.18*up)[:,None],(middle-.28*up)[:,None],ears-.18*up[:,None]],1),
        np.concatenate([(nose+.10*up)[:,None],(nose+.20*up)[:,None],
                        (ears+nose[:,None])*.5+.16*up[:,None]],1),
        np.concatenate([face[:,:3],(ears+nose[:,None])*.5],1),
        np.concatenate([ears,ears-.055*up[:,None]],1)]
    elbows,wrists = x[:,7:9],x[:,9:11]
    extension = np.stack([wrists+v*(wrists-elbows) for v in (0.,.22,.44,.60)],2)
    d = [np.linalg.norm(extension[:,:,:,None]-r[:,None,None],axis=-1).min((2,3))
         / scale[:,None] for r in regions]
    distance = np.stack(d,2)
    side = distance.min(-1).argmin(1)
    rows = np.arange(len(poses))
    descriptor = np.concatenate([(wrists[rows,side]-nose)/scale[:,None],
                                 .5*(elbows[rows,side]-nose)/scale[:,None]],1)
    return distance.min(1),side,descriptor


def affinity(side, descriptor, seconds):
    """Keep side and time separate from the keypoint similarity."""
    s = np.asarray(side)
    d,t = _finite(descriptor),_finite(seconds)
    n = len(t) if t.ndim == 1 else 0
    if (not n or s.shape!=(n,) or not np.isin(s,(0,1)).all() or d.shape!=(n,4)
            or not np.all(np.diff(t)>0)):
        raise ValueError('invalid gesture timeline')
    same = s[:,None]==s[None,:]
    diff = np.linalg.norm(d[:,None]-d[None,:],axis=-1)
    pose = np.exp(-diff**2/(2*.30**2))
    age = np.exp(-abs(t[:,None]-t[None,:])/4)
    # First matrix discounts repeated views; second restricts updates.
    return pose*(.5+.5*age)*np.where(same,1.,.5), pose*age*same


def opportunity(forecasts, *, radius=.22, mix='union'):
    """Map each estimate to the queried regions before reducing the expert axis."""
    dist = _finite(forecasts)
    if (dist.ndim!=3 or not all(dist.shape) or (dist < 0).any() or
            type(radius) not in (int,float) or not math.isfinite(radius) or radius<=0):
        raise ValueError('expected nonnegative time-by-expert-by-region distances')
    data = np.exp(-dist/radius)
    if mix=='union':
        return data.max(1)
    if mix=='mean':
        return data.mean(1)
    raise ValueError('unknown forecast combination')


@dataclass(frozen=True)
class Decision:
    index: int
    seed: bool
    default: int
    opportunity: tuple[float, ...]
    adjusted: tuple[float, ...]
    residual: tuple[float, ...]
    observed: tuple[float, ...]
    utility: float


@dataclass(frozen=True)
class Replay:
    roles: tuple[int, ...]
    observations: tuple[Decision, ...]

    @property
    def paid(self):
        return tuple(m.index for m in self.observations)


def revisit(prior, redundancy, related, goals, seed, budget, observe, *,
            mode='local', penalty=.25, tie=None):
    """Inspect an image only through the callback, and log the no-feedback alternative.

    The default comparison uses the *same* paid prefix at each decision.
    For end-to-end effects, replay a separate delayed branch. Responses are
    aligned nonnegative scores in [0, 1], not calibrated probabilities.
    """
    shape = np.shape(prior)
    if len(shape)!=2 or not all(shape):
        raise ValueError('expected positions by relations')
    n,d = shape
    x = _bounded(prior, shape)
    sim = _bounded(redundancy,(n,n))
    link = _bounded(related,(n,n))
    goals,seed = tuple(goals),tuple(seed)
    tie = tuple(range(n) if tie is None else tie)
    if (type(budget) is not int or not 1<=budget<=n or len(seed)>budget or
            not goals or any(type(i) is not int or not 0<=i<d for i in goals) or
            any(type(i) is not int or not 0<=i<n for i in seed) or
            len(set(goals))!=len(goals) or len(set(seed))!=len(seed) or
            not callable(observe) or any(type(i) is not int for i in tie) or
            sorted(tie)!=list(range(n)) or type(penalty) not in (int,float)
            or not 0<=penalty<=1 or mode not in ('local','global','delayed','residual','reverse')):
        raise ValueError('invalid acquisition plan')
    mask = np.zeros(d)
    mask[list(goals)] = 1.
    seen,log,receipts = [],[],[]
    for step in range(budget):
        residual = mask.copy()
        adjusted = x.copy()
        repeat = sim[:,seen].max(1) if seen else 0.
        weight = 1.-penalty*repeat
        def choose(scores):
            scores[seen] = -np.inf
            return int(np.lexsort((tie,-scores))[0])
        if seen and mode!='delayed':
            replies = np.array(receipts[::-1] if mode=='reverse' else receipts)
            if mode!='residual':
                residual *= (1.-replies.max(0))
            if mode!='global':
                k = link[:,seen]
                correction = (k @ (replies-x[seen]))/(1.+k.sum(1,keepdims=True))
                adjusted = np.clip(x+correction,0.,1.)
        fixed = step<len(seed)
        raw_score = (x*mask).sum(1)*weight
        gain = (adjusted*residual).sum(1)*weight
        default = seed[step] if fixed else choose(raw_score)
        pos = seed[step] if fixed else choose(gain)
        reply = _bounded(observe(pos),(d,))
        seen.append(pos)
        receipts.append(reply)
        tup = lambda a:tuple(map(float,a))
        log.append(Decision(pos,fixed,default,tup(x[pos]),tup(adjusted[pos]),
                            tup(residual),tup(reply),float(gain[pos])))
    return Replay(goals,tuple(log))
