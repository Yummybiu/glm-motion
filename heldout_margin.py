"""Numerically stable same-question corroboration from a held-out gallery.

Store compact visual vectors. Never store individual near-one cosines as
half precision. Exclude every entry of the query owner before searching.
"""
from __future__ import annotations

import numpy as np


def _unit(values, cols=None):
    v = np.asarray(values)
    if (v.ndim != 2 or not v.shape[1] or not len(v) or v.dtype.kind not in 'fiu'
            or cols is not None and v.shape[1] != cols):
        raise ValueError('a nonempty matrix of compatible vectors is required')
    v = v.astype(np.float64)
    if not np.isfinite(v).all():
        raise ValueError('invalid feature value')
    # Scale first to avoid overflow on large, valid inputs.
    scale = np.max(np.abs(v), axis=1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError('a zero vector has no direction')
    v /= scale
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class HeldOutMargin:
    """Compare top-k positive and negative neighbors for a single claim.

    The gallery is built from trusted, labeled examples. Rebuild when the
    owner, claim or gallery changes. Unknown examples are excluded. The
    visual evidence is optional. Its score alone cannot trigger a result.
    """

    def __init__(self, examples, owners, labels, owner, claim, *, k=3):
        owners, labels = tuple(owners), tuple(labels)
        x = np.asarray(examples)
        if (type(owner) is not str or not owner.strip() or claim not in ('phone', 'head')
                or type(k) is not int or k <= 0 or x.ndim != 2 or len(x) != len(owners)
                or len(labels) != len(x)
                or any(type(p) is not str or not p.strip() for p in owners)
                or any(type(z) is not int or z not in (-1, 0, 1) for z in labels)):
            raise ValueError('incompatible gallery entries')
        active = np.array([a != owner and y != 0 for a, y in zip(owners, labels)], bool)
        x = _unit(x[active])
        y = np.asarray(labels)[active]
        if min(int(np.sum(y == s)) for s in (-1, 1)) < k:
            raise ValueError('insufficient independent examples for a claim')
        self.owner, self.claim, self.k = owner, claim, k
        self.center = x.mean(axis=0)
        self.center.flags.writeable = False
        self.banks = []
        for s in (-1, 1):
            # A common translation cancels in squared distances. Normalizing
            # again after the shift would change which pictures are close.
            z = (x[y == s] - self.center).astype(np.float32)
            half = .5 * (z * z).sum(axis=1)
            z.flags.writeable = False
            half.flags.writeable = False
            self.banks.append((z, half))
        self.banks = tuple(self.banks)

    def score(self, query, owner, claim):
        if owner != self.owner or claim != self.claim:
            raise ValueError('wrong owner or claim')
        u = (_unit(query, len(self.center)) - self.center).astype(np.float32)
        result = np.zeros(len(u), dtype=np.float64)
        # Process blocks to bound the number of pairwise scores in memory.
        for start in range(0, len(u), 256):
            v = u[start:start + 256]
            h = .5 * (v * v).sum(axis=1, keepdims=True)
            out = result[start:start + len(v)]
            for sign, (z, half) in zip((-1, 1), self.banks):
                sim = v @ z.T - (h + half)
                nearest = np.partition(sim, -self.k, axis=1)[:, -self.k:]
                out += sign * nearest.mean(axis=1, dtype=np.float64)
        return result
