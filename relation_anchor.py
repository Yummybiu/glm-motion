"""Use a paid contact observation to update a *proposal*, never an answer.

Inputs are time-sorted pose forecasts, before each target view. The feedback
function receives one local candidate index at a time and returns four
nonnegative evidence weights in A,B,C,D order. Missing mass stands for none.
"""
from __future__ import annotations

import numpy as np

from joint_look import REGIONS, Schedule


def _anchors(x):
    """Match the four COCO regions in target_revisit.proximity."""
    nose = x[..., 0, :]
    eyes = x[..., 1:3, :].mean(-2)
    ears = x[..., 3:5, :]
    up = np.array([0., 1.])
    expand = lambda v: v[..., None, :]
    sides = (ears + expand(nose)) / 2.
    return (
        np.concatenate([expand(eyes - .18*up), expand(eyes - .28*up), ears - .18*up], -2),
        np.concatenate([expand(nose + .1*up), expand(nose + .2*up), sides + .16*up], -2),
        np.concatenate([x[..., :3, :], sides], -2),
        np.concatenate([ears, ears - .055*up], -2),
    )


def _projection(x):
    # All quantities are in torso lengths in a nose-centered frame.
    scale = np.linalg.norm((x[..., 5:7, :] - x[..., 11:13, :]).mean(-2), axis=-1).clip(15.)
    body = (x - x[..., 0:1, :]) / scale[..., None, None]
    wrist = body[..., 9:11, None, :]
    elbow = body[..., 7:9, None, :]
    tips = wrist + np.array([0., .22, .44, .60])[:, None] * (wrist - elbow)
    res = []
    for group in _anchors(body):
        delta = group[..., None, None, :, :] - tips[..., None, :]
        closest = (delta**2).sum(-1).argmin(-1)
        res.append(np.take_along_axis(delta, closest[..., None, None], -2).squeeze(-2))
    # [time, expert, arm, extension, role, xy]
    return np.stack(res, -2), body


class Anchors:
    """Immutable geometry shared between searches. No cross-query feedback."""

    def __init__(self, plan, forecasts):
        if not isinstance(plan, Schedule):
            raise TypeError("expected a Schedule")
        x = np.asarray(forecasts)
        if (x.dtype.kind not in 'fiu' or x.shape != (*plan.expected.shape[:2], 17, 2)
                or not np.isfinite(x).all() or np.max(np.abs(x.astype(float))) > 1e6):
            raise ValueError("expected finite COCO-17 pixels [time, experts, 17, 2]")
        delta, body = _projection(x.astype(float))
        d = np.linalg.norm(delta, axis=-1)
        proposal = np.exp(-d.min((2, 3)) / .22)
        dead = (plan.seed == 0.) & (plan.expected.max((1, 2)) == 0.)
        proposal[dead] = 0.
        if not np.allclose(proposal, plan.expected, rtol=2e-6, atol=1e-10):
            raise ValueError("forecast order or geometry disagrees with the schedule")
        self.plan = plan
        self.delta = delta
        self.body = np.concatenate([body[..., 9:11, :], .5*body[..., 7:9, :]], axis=-1)
        self.live = ~dead
        self.average = plan.expected.mean(1)
        for v in (self.delta, self.body, self.live, self.average):
            v.setflags(write=False)

    def transfer(self, index, weights, *, sign=1):
        """One observation, local alignment. Return updated proposal and its strength.

        The arm, extension and expert are latent. A soft match avoids committing
        to one fingertip in a crowded frame. Negative evidence cannot place it.
        """
        p = self.plan
        w = _check(weights)
        if type(index) is not int or not 0 <= index < len(p.seed) or sign not in (-1, 0, 1):
            raise ValueError("invalid point or ablation")
        best = int(w.argmax())
        support = float(w[best] - max(1. - w.sum(), np.delete(w, best).max()))
        if not self.live[index] or support <= 0.:
            return self.average, np.zeros(len(p.seed))
        diff = self.delta[index, ..., best, :]
        d = np.linalg.norm(diff, axis=-1)
        # An arm far from the face should not explain a positive result.
        fit = np.exp(-.5 * (d / .16)**2)
        norm = float(fit.sum())
        if norm <= 1e-8:
            return self.average, np.zeros(len(p.seed))
        confidence = support * float(fit.max())
        posterior = fit / norm
        travel = np.maximum(1., d / .20)
        offset = diff / travel[..., None]
        age = np.exp(-np.abs(p.seconds - p.seconds[index]) / 5.)
        allowed = (np.array(p.episode) == p.episode[index]) & self.live
        motion = ((self.body - self.body[index])**2).sum(-1)
        similarity = np.exp(-.5 * motion / .40**2)
        # Sum only over hypotheses involving the same arm as in the source.
        local = posterior[None] * similarity[..., None]
        influence = local.sum((1, 2, 3))
        strength = confidence * np.sqrt(influence) * age * allowed
        # Distance to each role's nearest original anchor after applying the offset.
        diff = self.delta - sign * offset[None, ..., None, :]
        estimate = np.exp(-np.linalg.norm(diff, axis=-1)/.22)
        updated = np.einsum("ntae,ntaeq->nq", local, estimate)
        updated /= np.maximum(influence[:, None], 1e-12)
        return np.clip(updated, 0., 1.), strength


def _check(weights):
    w = np.asarray(weights)
    if (w.shape != (4,) or w.dtype.kind not in 'fiu' or not np.isfinite(w).all()
            or np.any(w < 0.) or w.astype(float).sum() > 1. + 1e-8):
        raise ValueError("expected four nonnegative region weights summing to at most one")
    return w.astype(float)


def choose(geometry, codes, observe, *, budget=4, sign=1, feedback=True,
           correction=True, shared=True):
    """Spend each credit once. Only visited indices may go to a separate reader."""
    if (not isinstance(geometry, Anchors) or type(budget) is not int or not 1 <= budget <= 4
            or type(codes) is not tuple or not 1 <= len(codes) <= 2
            or any(c not in REGIONS for c in codes) or len(set(codes)) != len(codes)
            or type(sign) is not int or sign not in (-1, 0, 1)
            or any(type(v) is not bool for v in (feedback, correction, shared))
            or not callable(observe)):
        raise ValueError("bad contact question or budget")
    p = geometry.plan
    n = len(p.seed)
    want = np.array([float(c in codes) for c in REGIONS])
    evidence = np.zeros(4)
    anchors = np.zeros_like(geometry.average)
    mass = np.zeros(n)
    paid, log = [], []
    for _ in range(min(n, budget)):
        prior = geometry.average
        rel = (.25*prior + anchors) / (.25+mass[:, None])
        if not paid and shared:
            value = p.seed.copy()
        else:
            rivals = np.broadcast_to(evidence, (4, 4)).copy()
            np.fill_diagonal(rivals, -1.)
            other, trust = rivals.argmax(1), rivals.max(1)
            rival = trust * rel[:, other] + (1.-trust)*rel.mean(1, keepdims=True)
            task = rel * np.clip(1. + rel - rival, 0., 2.)
            value = task @ (want * np.maximum(.02, 1.-evidence))
            if paid:
                value *= 1. - .25 * p.similar[:, paid].max(1)
        value[paid] = -np.inf
        index = int(np.lexsort((p.tie, -value))[0])
        paid.append(index)
        ans = observe(index)
        w = None if ans is None else _check(ans)
        log.append(dict(index=index, time=float(p.seconds[index]), episode=p.episode[index],
                        priority=float(value[index]), mass=float(mass[index]),
                        prior=prior[index].tolist(), revised=rel[index].tolist(),
                        strongest_before=evidence.tolist(), weights=None if w is None else w.tolist()))
        if feedback and w is not None:
            np.maximum(evidence, w, out=evidence)
            if correction and len(paid) < min(n, budget):
                updated, strength = geometry.transfer(index, w, sign=sign)
                anchors += strength[:, None] * updated
                mass += strength
    return dict(attempted=paid, used=len(paid), budget=budget, visits=log)
