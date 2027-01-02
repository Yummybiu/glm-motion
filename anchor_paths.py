"""Find the first grip on either side of one paid, free action.

The input scores are potentials, not calibrated log odds. The model is a
two-state chain with a cost for every switch. For each half of a recording,
condition on a free anchor and sum over suffixes following the first grip.
Include paths on which no grip occurs. A missing image supplies no state
evidence. Hard constraints can be added for reviewed signs.

This is sampled-time inference. Even an unambiguous posterior cannot
certify continuity between images.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, tanh
from statistics import median

import numpy as np


def _scalar(x, *, minimum=-1e6, maximum=1e6):
    return type(x) in (float, int) and isfinite(x) and minimum <= x <= maximum


def _integer(x, n):
    return type(x) is int and 0 <= x < n


def _side(emissions, locks, cost):
    """Suffix sums and the first passage law. Columns are free and held."""
    n = len(emissions)
    scores = np.column_stack((-emissions, emissions))
    scores[locks > 0, 0] = -np.inf
    scores[locks < 0, 1] = -np.inf
    # Conditional transition to a grip given the previous state. No
    # prefix probability is needed after a fixed previous state.
    step = np.empty((n, 2))
    suffix = np.zeros(n + 1)
    best = suffix.copy()
    a = b = x = y = 0.
    for j in range(n - 1, -1, -1):
        f, h = scores[j]
        free, held = f + a, h + b
        a, b = np.logaddexp(free, held - cost), np.logaddexp(free - cost, held)
        step[j] = np.exp(held - cost - a), np.exp(held - b)
        suffix[j] = b
        x, y = max(x + f, y + h - cost), max(x + f - cost, y + h)
        best[j] = y
    prefix = np.r_[0., np.cumsum(scores[:, 0])]
    mass = prefix.copy()
    optimum = prefix.copy()
    mass[:-1] += scores[:, 1] - cost + suffix[1:]
    optimum[:-1] += scores[:, 1] - cost + best[1:]
    weight = np.exp(mass - np.max(mass))
    return weight / weight.sum(), optimum, np.clip(step, 0., 1.)


def _windows(p, tolerance, symmetric=False):
    """Candidate distance k succeeds for true distances k..k+tolerance.

    A distance larger than the true one puts a grip inside the proposed
    free interval. The symmetric option deliberately ignores this rule.
    The final (absent) entry is never accepted as a boundary.
    """
    if type(tolerance) is not int or tolerance < 0 or type(symmetric) is not bool:
        raise ValueError('invalid loss')
    values = p[:-1].copy()
    for j in range(1, min(len(values), tolerance + 1)):
        values[:-j] += p[j:-1]
        if symmetric:
            values[j:] += p[:-1-j]
    return values


@dataclass(frozen=True, eq=False)
class Side:
    """Array entries start at distance one. The final mass is for no grip."""
    clock: tuple[int, ...]
    probability: np.ndarray
    path: np.ndarray
    kernel: np.ndarray
    allowed: np.ndarray
    readable: np.ndarray

    def choose(self, rule='risk', *, tolerance=1):
        values = _windows(self.probability, tolerance, rule == 'symmetric')
        if rule == 'mode':
            objective = self.probability
        elif rule == 'path':
            objective = self.path
        elif rule == 'median':
            j = int(np.searchsorted(np.cumsum(self.probability), .5))
            return self.clock[j] if j < len(self.clock) and self.allowed[j] else None
        elif rule in ('risk', 'symmetric'):
            objective = np.r_[values, self.probability[-1]]
        else:
            raise ValueError('unknown decision rule')
        j = int(np.argmax(np.where(np.r_[self.allowed, True], objective, -np.inf)))
        if j == len(self.clock) or objective[j] <= objective[-1]:
            return None
        return self.clock[j]

    def _joint(self):
        """For each additional image j, P(first grip = i, grip at j)."""
        joint = np.zeros_like(self.probability)
        for j, (a, b) in enumerate(self.kernel):
            joint[:j] = a * self.probability[:j] + (b - a) * joint[:j]
            joint[j] = self.probability[j]
            yield joint.copy()

    def confidence(self, *, tolerance=1):
        return float(_windows(self.probability, tolerance)[self.allowed].max(initial=0.))

    def probes(self, *, tolerance=1, accuracy=1.):
        """Expected change in best supported endpoint mass after one sign.

        For planning, the value of not issuing a boundary is zero. Only
        success on an existing interval counts. The production decision
        also has an abstention gate. The sign sensor has assumed symmetric
        accuracy. The result is a ranking under this model, not an estimate
        of accuracy on real trips to the reader.
        """
        if not _scalar(accuracy, minimum=.5, maximum=1.):
            raise ValueError('invalid observation model')
        p = self.probability
        mass = _windows(p, tolerance)
        best = self.confidence(tolerance=tolerance)
        for j, joint in enumerate(self._joint()):
            if not self.readable[j]:
                continue
            p_h = float(np.clip(joint.sum(), 0., 1.))
            gain_h = (1. - accuracy) * mass + (2. * accuracy - 1.) * _windows(joint, tolerance)
            after = gain_h[self.allowed].max(initial=0.)
            after += (mass - gain_h)[self.allowed].max(initial=0.)
            yield self.clock[j], p_h, max(0., float(after) - best)


@dataclass(frozen=True, eq=False)
class Around:
    anchor: int
    left: Side
    right: Side

    def propose(self, rule='risk', *, tolerance=1):
        a = self.left.choose(rule, tolerance=tolerance)
        d = self.right.choose(rule, tolerance=tolerance)
        if a is None or d is None:
            return None
        return (a, a + 1, d - 1, d)

    def options(self, *, tolerance=1, accuracy=1.):
        """Return clock, predicted held probability and joint expected gain."""
        for side, other in ((self.left, self.right), (self.right, self.left)):
            multiplier = other.confidence(tolerance=tolerance)
            for tick, pr, gain in side.probes(tolerance=tolerance, accuracy=accuracy):
                yield tick, pr, gain * multiplier


def around(scores, anchor, *, observed=None, edits=(), cost=2., sharpness=1.):
    """Condition a two-state chain on an observed free action.

    'edits' are pairs (tick, sign) for additional paid reads. A zero is
    inconclusive. Predictions cannot straddle a missing image. State
    inference across such images is latent and keeps a separate no-grip
    outcome. Readability is independent of the signed score, including zero.
    """
    scores = tuple(scores)
    n = len(scores)
    if observed is None:
        observed = (True,) * n
    observed = tuple(observed)
    if (not _integer(anchor, n) or not all(_scalar(x) for x in scores)
            or len(observed) != n or not all(type(x) is bool for x in observed)
            or not observed[anchor] or not _scalar(cost, minimum=0, maximum=100)
            or not _scalar(sharpness, minimum=.001, maximum=100)):
        raise ValueError('invalid observation grid or path model')
    scale = max(1e-6, median(abs(s) for s, ok in zip(scores, observed) if ok))
    z = np.array([.5 * sharpness * tanh(x / scale) if ok else 0.
                  for x, ok in zip(scores, observed)])
    locks = np.zeros(n, dtype=np.int8)
    seen = set()
    for i, v in edits:
        if (not _integer(i, n) or not observed[i] or i in seen
                or type(v) is not int or abs(v) > 1 or i == anchor and v > 0):
            raise ValueError('invalid, repeated or conflicting observation')
        seen.add(i)
        locks[i] = v

    def one(step):
        ticks = tuple(range(anchor + step, n if step > 0 else -1, step))
        idx = np.array(ticks, dtype=np.intp)
        p, path, kernel = _side(z[idx], locks[idx], cost * sharpness)
        visible = np.array([observed[j] for j in ticks], dtype=bool)
        allowed = np.logical_and.accumulate(visible) & np.isfinite(path[:-1])
        readable = np.array([observed[j] and j not in seen for j in ticks], dtype=bool)
        for ar in (p, path, kernel, allowed, readable):
            ar.setflags(write=False)
        return Side(ticks, p, path, kernel, allowed, readable)

    return Around(anchor, one(-1), one(1))
