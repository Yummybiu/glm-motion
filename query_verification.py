"""Budgeted direct verification of a cross-session prediction.

Selection may use scores from already-read support clips and pose geometry.
The GLM rows on the requested targets are not visible until after planning.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from rotation_reader import canonical, conditional
from selective_index import utility


def _probabilities(array):
    x = np.asarray(array, dtype=float)
    if (x.ndim != 2 or not len(x) or x.shape[1] < 2 or not np.isfinite(x).all()
            or np.any(x < 0.) or not np.allclose(x.sum(1), 1., atol=1e-7, rtol=0.)):
        raise ValueError("Expected conditional distributions")
    return x


def prioritize(keys, p, *, method="margin", triples=(), frame_p=None,
               distances=None, seed=0):
    p = _probabilities(p)
    if len(keys) != len(p) or len(set(keys)) != len(keys):
        raise ValueError("One opaque key per clip required")
    top = np.sort(p, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    gain = np.zeros(len(keys))
    if method == "margin":
        gain = -margin
    elif method == "entropy":
        gain = -np.sum(p * np.log(np.maximum(p, 1e-30)), axis=1)
    elif method in ("value", "switch"):
        for group in triples:
            if (len(group) != 3 or len(set(group)) != 3
                    or any(type(i) is not int or not 0 <= i < len(keys) for i in group)):
                raise ValueError("Need three distinct row indices")
            if method == "value":
                for column in p[list(group)].T:
                    for j, (val, _) in zip(group, utility(column)):
                        gain[j] += val
            else:
                a, b, c = p[list(group)].argmax(1)
                if a != b and b != c:
                    for j in group:
                        gain[j] += 1.
    elif method == "disagreement":
        f = np.asarray(frame_p, dtype=float)
        if f.shape != (len(keys), 3, p.shape[1]):
            raise ValueError("Need three distributions per clip")
        _probabilities(f.reshape(-1, p.shape[1]))
        gain = np.square(f - p[:, None, :]).sum((1, 2))
    elif method == "distance":
        gain = np.asarray(distances, dtype=float)
        if gain.shape != (len(keys),) or not np.isfinite(gain).all() or np.any(gain < 0):
            raise ValueError("Need a nonnegative distance per clip")
    elif method == "random":
        return tuple(sorted(range(len(keys)),
                            key=lambda j: sha256(f"{seed}/{keys[j]}".encode()).digest()))
    else:
        raise ValueError("Unknown selection policy")
    return tuple(sorted(range(len(keys)), key=lambda i: (-round(float(gain[i]), 12),
                                                        round(float(margin[i]), 12), keys[i])))


@dataclass(frozen=True)
class Verification:
    labels: tuple
    scores: tuple
    requested: tuple
    reused: tuple


def verify(p, order, cached, read_row, budget, *, shift=0, direct_weight=.5, reuse=True):
    """Choose unseen targets, read only those, and keep one output per clip.

    cached maps index to a class distribution for that exact clip. Every
    additional call returns logits in option order at the configured shift.
    The budget counts only fresh reads. No label is required.
    """
    x = _probabilities(p)
    order = tuple(order)
    if (sorted(order) != list(range(len(x))) or any(type(i) is not int for i in order)
            or type(budget) is not int or budget < 0 or type(shift) is not int
            or not 0 <= shift < x.shape[1] or not 0 <= direct_weight <= 1
            or any(type(i) is not int or not 0 <= i < len(x) for i in cached)):
        raise ValueError("Invalid verification request")
    requested = tuple(i for i in order if i not in cached)[:budget]
    reused = tuple(sorted(cached)) if reuse else ()
    y = x.copy()

    def blend(i, row):
        if len(row) != x.shape[1]:
            raise ValueError("Mismatched vocabulary")
        y[i] = (1 - direct_weight) * x[i] + direct_weight * np.asarray(row)

    if reused:
        _probabilities([cached[j] for j in reused])
    for i in reused:
        blend(i, cached[i])
    for i in requested:
        blend(i, conditional(canonical(read_row(i), shift)))
    return Verification(tuple(map(int, y.argmax(1))), tuple(tuple(map(float, r)) for r in y),
                        requested, reused)
