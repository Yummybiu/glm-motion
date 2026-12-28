"""Distribute the cost of counterbalancing answer letters over support clips.

The assignment never receives GLM outputs. Each support is observed only once.
Calibration is post-processing across groups, with no ground-truth labels.
"""
from hashlib import sha256

import numpy as np

from rotation_reader import canonical


def batches(distances, classes=6, *, random_keys=None, seed=0):
    """Partition a fixed coverage order, using either similar poses or a shuffle."""
    d = np.asarray(distances, dtype=float)
    if (d.ndim != 3 or d.shape[0] != d.shape[2] or d.shape[1] != 3
            or type(classes) is not int or classes < 2 or not len(d) or len(d) % classes
            or np.isnan(d).any() or np.any(d < 0)):
        raise ValueError("Expected a square support distance table and full groups")
    if random_keys is not None:
        if len(set(random_keys)) != len(d) or len(random_keys) != len(d):
            raise ValueError("Require distinct opaque shuffle keys")
        order = sorted(range(len(d)), key=lambda i: _digest(seed, random_keys[i]))
        return tuple(tuple(order[j:j+classes]) for j in range(0, len(d), classes))
    directed = d.sum(1)
    similarity_cost = directed + directed.T
    remaining = list(range(len(d)))
    result = []
    while remaining:
        anchor = remaining.pop(0)
        # Infinite costs (same session) sort last, ties keep coverage order.
        neighbours = sorted(remaining, key=lambda j: similarity_cost[anchor, j])[:classes-1]
        result.append((anchor, *neighbours))
        chosen = set(neighbours)
        remaining = [i for i in remaining if i not in chosen]
    return tuple(result)


def _digest(*args):
    return sha256("/".join(str(v) for v in args).encode("utf-8")).digest()


def assign(groups, seed=0, shift=0):
    """Return row indices arranged as [group, rotation], not by class label."""
    if not groups or not groups[0]:
        raise ValueError("No supports")
    n = len(groups[0])
    if (type(shift) is not int or not 0 <= shift < n or n < 2
            or any(len(g) != n for g in groups)
            or sorted(i for g in groups for i in g) != list(range(len(groups) * n))):
        raise ValueError("Supports must form disjoint, complete groups")
    out = []
    for j, group in enumerate(groups):
        start = (int.from_bytes(_digest("offset", seed, j)[:8], "big") + shift) % n
        out.append(tuple(group[(r - start) % n] for r in range(n)))
    return tuple(out)


def observe(groups, read_row):
    """The provider only receives the scheduled (index, offset)."""
    schedule = tuple(tuple(g) for g in groups)
    if not schedule or len(schedule[0]) < 2:
        raise ValueError("Empty or malformed schedule")
    n = len(schedule[0])
    if (any(len(g) != n for g in schedule)
            or sorted(i for g in schedule for i in g) != list(range(n * len(schedule)))):
        raise ValueError("Duplicate or missing clip")
    aligned = []
    for group in schedule:
        canonical_rows = []
        for r, i in enumerate(group):
            row = canonical(read_row(i, r), r)
            if len(row) != n:
                raise ValueError("Inconsistent vocabulary")
            canonical_rows.append(row)
        aligned.append(canonical_rows)
    return np.asarray(aligned)


def corrections(aligned):
    """Estimate a per-group held-out logit adjustment. Return shifts to subtract.

    Aligned rows have shape [group, rotation, class]. The mean residual also
    equals the per-rotation semantic mean minus the global semantic mean.
    """
    a = np.asarray(aligned, dtype=np.float64)
    if (a.ndim != 3 or a.shape[0] < 2 or a.shape[1] != a.shape[2] or a.shape[1] < 2
            or not np.isfinite(a).all()):
        raise ValueError("Require two or more complete finite groups")
    n = a.shape[-1]
    centered = a - a.mean(-1, keepdims=True)
    residual = centered - centered.mean(1, keepdims=True)
    other = (np.arange(len(a))[:, None] + np.arange(1, len(a))) % len(a)
    # Leave the entire group out, including the target clip.
    med = np.median(residual[other], axis=1)
    avg = residual[other].mean(1)
    # Re-express in token slots, pool across classes, then unrotate.
    slot = np.stack([np.roll(avg[:, r], -r, axis=1) for r in range(n)], axis=1).mean(1)
    pooled = np.stack([np.roll(slot, r, axis=1) for r in range(n)], axis=1)
    return {"raw": np.zeros_like(med), "median": med, "mean": avg,
            "position": pooled, "mismatch": np.roll(med, 1, axis=1)}


def beliefs(schedule, aligned, bias):
    """Return one conditional distribution per original support clip."""
    a = np.asarray(aligned, dtype=float)
    b = np.asarray(bias, dtype=float)
    order = np.asarray(schedule)
    if (a.ndim != 3 or a.shape != b.shape or a.shape[:2] != order.shape
            or not a.size or a.shape[1] != a.shape[2] or not np.isfinite(a).all()
            or not np.isfinite(b).all() or order.dtype.kind not in "iu"
            or sorted(order.ravel().tolist()) != list(range(order.size))):
        raise ValueError("Invalid score mapping")
    z = (a - b).reshape(order.size, -1)
    z -= z.max(1, keepdims=True)
    exp = np.exp(z)
    out = np.empty_like(z)
    out[order.ravel()] = exp / exp.sum(1, keepdims=True)
    return out
