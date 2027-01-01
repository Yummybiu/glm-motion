"""Choose up to four observations for one or two contact questions.

Forecasts direct the visits. Only a paid image and its own binary answers
can establish a hit. A separate authority must bind them to source clocks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from evidence_acquisition import with_none
from region_session import AREAS
from target_revisit import proximity, affinity


REGIONS = tuple(AREAS)


def _array(x):
    z = np.asarray(x)
    if z.dtype.kind not in 'fiu' or not np.isfinite(z).all():
        raise ValueError('finite numeric array required')
    copy = np.array(z, dtype=float, copy=True)
    if not np.isfinite(copy).all():
        raise ValueError('values outside floating point range')
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True)
class Schedule:
    """Static information only. Local evidence updates may not cross a rest."""
    expected: np.ndarray         # [candidate, expert, four regions]
    seed: np.ndarray
    similar: np.ndarray
    affinity: np.ndarray
    seconds: np.ndarray
    episode: tuple[int, ...]
    tie: tuple[int, ...]

    def __post_init__(self):
        if type(self.tie) is not tuple or type(self.episode) is not tuple:
            raise ValueError('expected tuple for episode and tie')
        n = len(self.tie)
        if (not n or len(self.episode) != n or
                not all(type(k) is int and k >= 0 for k in (*self.tie, *self.episode))
                or sorted(self.tie) != list(range(n))
                or list(self.episode) != sorted(self.episode)):
            raise ValueError('bad episode or tie order')
        for key in ('expected', 'similar', 'affinity', 'seed', 'seconds'):
            z = _array(getattr(self, key))
            if key == 'expected':
                if z.ndim != 3 or z.shape[0] != n or not z.shape[1] or z.shape[2] != 4:
                    raise ValueError('expected [time, expert, region]')
            elif key in ('similar', 'affinity'):
                if z.shape != (n,n) or not np.allclose(z,z.T,rtol=0.,atol=1.e-10):
                    raise ValueError('expected symmetric motion affinities')
            elif z.shape != (n,):
                raise ValueError('expected timeline vector')
            if key == 'seconds':
                if np.any(np.diff(z) <= 0.) or np.any(z < 0.):
                    raise ValueError('invalid time sequence')
            elif np.any((z < 0.) | (z > 1.)):
                raise ValueError('expected bounded scores')
            object.__setattr__(self, key, z)

    @classmethod
    def from_poses(cls, hold, linear, estimates, seconds, episode, *, tie=None, missing=()):
        """COCO-17 pixels (640x360). Each forecast must exclude the target view.

        Supply actual source seconds, one episode key per candidate in time
        order and one or more independent hypotheses, e.g. latent and
        kinematic predictions. At missing sites all priorities start at zero.
        """
        a,b = _array(hold),_array(linear)
        if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (17,2):
            raise ValueError('incompatible pose observations')
        n = len(a)
        branches = [_array(z) for z in estimates]
        if not branches or any(u.shape != a.shape for u in branches):
            raise ValueError('missing or incompatible predictions')
        offsets,side,features = proximity(.5*(a+b))
        proposals = np.stack([np.exp(-proximity(u)[0]/.22) for u in branches],1)
        initial = np.exp(-offsets.min(1)/.35)
        similar,nearby = affinity(side,features,seconds)
        for k in missing:
            if type(k) is not int or not 0 <= k < n:
                raise ValueError('bad missing index')
            proposals[k] = 0.
            initial[k] = 0.
            for matrix in (similar,nearby):
                matrix[:,k] = matrix[k,:] = 0.
                matrix[k,k] = 1.
        return cls(proposals,initial,similar,nearby,seconds,tuple(episode),
                   tuple(range(n) if tie is None else tie))


def _response(values, n):
    if values is None:
        return None
    if (type(values) not in (tuple,list) or len(values) != n or
            not all(type(v) in (float,int) and math.isfinite(v) for v in values)):
        raise ValueError('invalid observation')
    return tuple(map(float,values))


def _winner(values, role):
    return values[role] > max(0.,*values[:role],*values[role+1:])


def select(schedule, codes, read, check, *, budget=4, fallback=False,
           feedback=True, learn=True, first_shared=True):
    """Call read(j) once per paid image, then check(j, region) only as needed.

    read returns four signed margins vs. background. check returns the two
    aligned yes-minus-no margins. None means unavailable. A failed view
    costs a visit. Distinct visits share no answers. Two questions share
    a single budget and the binary call cache, even when both use fallback.
    """
    codes = tuple(codes)
    if (not isinstance(schedule,Schedule) or not callable(read) or not callable(check)
            or any(type(c) is not str or c not in REGIONS for c in codes)
            or len(codes) not in (1,2) or len(set(codes)) != len(codes)
            or type(budget) is not int or not 1 <= budget <= 4
            or any(type(v) is not bool for v in (fallback,feedback,learn,first_shared))):
        raise ValueError('invalid evidence retrieval request')

    z = schedule
    n,experts,_ = z.expected.shape
    want = np.array([float(c in codes) for c in REGIONS])
    rest = np.equal.outer(z.episode,z.episode)
    local = z.affinity*rest
    votes = np.zeros((n,experts))
    typical = z.expected.mean(1)
    correction = np.zeros((n,4))
    strongest = np.zeros(4)
    attempts, usable, observations, log = [], [], {}, []
    for step in range(min(n,budget)):
        weights = np.exp(np.clip(votes,-6.,6.))
        weights /= weights.sum(1,keepdims=True)
        if step == 0 and first_shared:
            priority = z.seed.copy()
        else:
            rel = (np.einsum('ne,nej->nj',weights,z.expected)
                   if usable and experts>1 and learn else typical)
            if usable:
                rel = np.clip(rel+correction/(1+local[:,usable].sum(1,keepdims=True)),0.,1.)
            # Most supported competing region for each possible question.
            competitors = np.broadcast_to(strongest,(4,4)).copy()
            np.fill_diagonal(competitors,-1.)
            competitor = competitors.argmax(1)
            trust = competitors.max(1)
            alternative = trust*rel[:,competitor]+(1-trust)*rel.mean(1,keepdims=True)
            task = rel*np.clip(1.+(rel-alternative),0.,2.5)
            priority = task @ (want*np.maximum(.02,1.-strongest))
            if attempts:
                priority *= 1.-.25*z.similar[:,attempts].max(1)
        priority[attempts] = -np.inf
        index = int(np.lexsort((z.tie,-priority))[0])
        attempts.append(index)
        value = _response(read(index),4)
        observations[index] = value
        log.append(dict(index=index, time=float(z.seconds[index]), episode=z.episode[index],
                        priority=float(priority[index]), weights=weights[index].tolist(),
                        strongest_before=strongest.tolist(), margins=value))
        if value is None or not feedback:
            continue
        usable.append(index)
        evidence = with_none(value)
        np.maximum(strongest,evidence,out=strongest)
        correction += .5*local[:,index,None]*(evidence-typical[index])
        if experts > 1 and learn:
            influence = (.6*local[:,index]+.4*rest[:,index]*
                         np.exp(-np.abs(z.seconds-z.seconds[index])/4))
            forecasts = z.expected[index]
            delta = forecasts-forecasts.mean(1,keepdims=True)
            agreement = -(forecasts.max(1)-evidence.sum())**2 + delta@evidence
            votes += influence[:,None]*(3.*(agreement-agreement.mean()))

    memo = {}

    def ask(j, c):
        key = (j,c)
        if key not in memo:
            memo[key] = _response(check(j,c),2)
        return memo[key]

    def mean(pair):
        return None if pair is None else .5*pair[0]+.5*pair[1]

    def assess(c):
        k = REGIONS.index(c)
        available = {j:v for j,v in observations.items() if v is not None and v[k]>0}
        nominated = [j for j,v in available.items() if _winner(v,k)]
        alternative = not nominated and fallback
        if alternative:
            for j in available:
                responses = tuple(mean(ask(j,m)) for m in REGIONS)
                if None not in responses and _winner(responses,k):
                    nominated.append(j)
        if not nominated:
            return dict(index=None, reason='no_support', alternative=alternative)
        high = max(available[j][k] for j in nominated)
        best = [j for j in nominated if available[j][k]==high]
        if len(best)>1:
            return dict(index=None, reason='tie', alternative=alternative)
        j = best[0]
        confirm = mean(ask(j,c))
        if confirm is None or confirm<=0.:
            return dict(index=None, proposed=j, reason='missing' if confirm is None else 'rejected',
                        alternative=alternative)
        return dict(index=j, margin=high, binary=confirm, reason='candidate',
                    alternative=alternative)

    answers = {c:assess(c) for c in codes}
    return dict(answers=answers, budget=budget, used=len(attempts), visits=log,
                checks=[dict(index=j,code=c,margins=row) for (j,c),row in memo.items()],
                attempted=attempts, rank_calls=len(attempts), binary_calls=len(memo))
