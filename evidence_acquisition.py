"""A bounded observation loop for complementary visual questions.

The controller owns the clock and the read cap. The detector forecasts
opportunities, and the callback supplies support only at *paid* positions.
Weights are heuristics, not probabilities. This module has no video access.
"""
from dataclasses import dataclass
import math
from typing import Callable

import numpy as np


def with_none(margins, *, temperature=1.):
    """Scores relative to a shared 'none' option. The output excludes none."""
    values = np.asarray(margins, dtype=float)
    if (values.ndim not in (1, 2) or not values.shape[-1] or not np.isfinite(values).all()
            or type(temperature) not in (int,float) or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('invalid logits or temperature')
    with np.errstate(over='ignore', invalid='ignore'):
        v = values/temperature
    if not np.isfinite(v).all():
        raise ValueError('invalid scaled logits')
    none = np.zeros(v.shape[:-1]+(1,))
    x = np.concatenate((v, none), axis=-1)
    with np.errstate(over='ignore'):
        exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return (exp / exp.sum(axis=-1, keepdims=True))[..., :-1]


def mix_opportunities(distances, weights, *, radius):
    """Mix proximity *after* applying the distance kernel, over the expert axis."""
    dist, w = np.asarray(distances, float), np.asarray(weights, float)
    if (dist.ndim != 3 or not all(dist.shape) or w.shape != dist.shape[:2]
            or type(radius) not in (float,int) or not math.isfinite(radius) or radius <= 0
            or not np.isfinite(dist).all() or not np.isfinite(w).all()
            or np.any(dist < 0) or np.any(w < 0) or np.any(w.sum(axis=1)<=0)
            or not np.isfinite(w.sum(axis=1)).all()):
        raise ValueError('expected nonnegative time-by-expert distances and weights')
    return np.einsum('te,ter->tr', w/w.sum(1,keepdims=True), np.exp(-dist/radius)).clip(0,1)


@dataclass(frozen=True)
class Visit:
    index: int
    seed: bool
    before: tuple[float, ...]
    support: tuple[float, ...]
    value: float | None


@dataclass(frozen=True)
class Trace:
    visits: tuple[Visit, ...]
    goals: tuple[int, ...]

    @property
    def paid(self):
        return tuple(v.index for v in self.visits)


def _bounded(x, shape):
    a = np.array(x, dtype=float, copy=True)
    if (a.shape != shape or not np.isfinite(a).all() or (a<0).any() or (a>1).any()):
        raise ValueError('expected finite support in [0,1] with the right shape')
    return a


def acquire(opportunity, similarity, goals, seed, budget, observe: Callable,
            *, penalty=.25, tie=None):
    """Choose one unobserved position at a time, inclusive of initial views.

    All goals have equal weight. For just one goal with support < 1, the
    remaining scalar cannot change the argmax. Test single-goal feedback
    separately. Missing observations must fail or be explicitly modelled.
    """
    shape = np.shape(opportunity)
    if len(shape) != 2 or not all(shape):
        raise ValueError('expected positions by roles')
    n,d = shape
    x = _bounded(opportunity,shape)
    s = _bounded(similarity,(n,n))
    goals, seed = tuple(goals), tuple(seed)
    tie = tuple(range(n) if tie is None else tie)
    if (type(budget) is not int or not len(seed) <= budget <= n or budget < 1 or
            type(penalty) not in (int,float) or not 0 <= penalty <= 1 or not callable(observe)
            or not goals or any(type(i) is not int or not 0 <= i < d for i in goals)
            or any(type(i) is not int or not 0 <= i < n for i in seed)
            or len(set(seed)) != len(seed) or len(set(goals)) != len(goals)
            or any(type(i) is not int for i in tie) or sorted(tie) != list(range(n))):
        raise ValueError('invalid question, time, seed, order or observation cap')
    requested = np.zeros(d)
    requested[list(goals)] = 1.
    seen, visited, history = np.zeros(d), [], []
    for step in range(budget):
        residual = requested*(1-seen)
        first = step < len(seed)
        if first:
            index, value = seed[step], None
        else:
            redundant = s[:,visited].max(1) if visited else 0.
            utility = (x*residual).sum(axis=1)*(1.-penalty*redundant)
            utility[visited] = -np.inf
            index = int(np.lexsort((tie,-utility))[0])
            value = float(utility[index])
        visited.append(index)
        evidence = _bounded(observe(index),(d,))
        history.append(Visit(index, first, tuple(map(float,residual)), tuple(map(float,evidence)),value))
        seen = np.maximum(evidence,seen)
    return Trace(tuple(history),goals)
