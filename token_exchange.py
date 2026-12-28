"""Build and score same-coordinate, equal-budget interventions in paired inputs.

Images must have the same patch layout. No dependency on a particular VLM.
Callers are responsible for matching the model's actual patch permutation.
"""
from dataclasses import dataclass
import numpy as np


def nearest_cells(points, size, grid, budget):
    """Row-major cells nearest to either member's points, stable tie order."""
    xy = np.asarray(points, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all()
            or type(grid) is not int or grid < 1 or type(budget) is not int
            or not 1 <= budget <= grid ** 2 or not np.isfinite(size) or size <= 0):
        raise ValueError("Invalid token layout")
    centers = np.stack(np.meshgrid(np.arange(grid), np.arange(grid)), -1)
    centers = (centers.reshape(-1, 2) + .5) * (size / grid)
    dist = np.square(centers[:, None] - xy[None]).sum(-1).min(-1)
    return np.sort(np.argsort(dist, kind="stable")[:budget])


def exchange(states, positions):
    """NumPy reference for a symmetric patch. Batch order is A0 B0 A1 B1 ..."""
    f, pos = np.asarray(states), np.asarray(positions)
    if (f.ndim != 3 or min(f.shape) < 1 or len(f) % 2
            or pos.ndim != 2 or pos.shape[0] * 2 != len(f) or not pos.shape[1]
            or pos.dtype.kind not in "iu" or pos.min() < 0 or pos.max() >= f.shape[1]
            or any(len(set(row)) != len(row) for row in pos)):
        raise ValueError("Invalid states or pair indices")
    ix = np.arange(len(f))[:, None]
    chosen = pos.repeat(2, axis=0)
    result = f.copy()
    result[ix, chosen] = f[ix ^ 1, chosen]
    return result


@dataclass(frozen=True)
class ExchangeCounts:
    discordant_pairs: int
    repair: int
    damage: int
    both_directions: int
    both_correct_pairs: int
    newly_wrong_rows: int
    both_wrong_pairs: int
    newly_correct_rows: int


def summarize_exchange(original, intervention, labels):
    """Count directions separately. A flip pair has one chance in each direction."""
    o, z, y = map(np.asarray, (original, intervention, labels))
    if (o.ndim != 3 or z.shape != o.shape or o.shape[1] != 2 or o.shape[2] < 2
            or not len(o) or y.shape != (len(o),) or y.dtype.kind not in "iu"
            or min(y) < 0 or max(y) >= o.shape[2]
            or not np.isfinite(o).all() or not np.isfinite(z).all()):
        raise ValueError("Expected paired option logits and one class per pair")
    a = o.argmax(2) == y[:, None]
    b = z.argmax(2) == y[:, None]
    flip = a[:, 0] != a[:, 1]
    repair = (b & ~a).any(1) & flip
    damage = (a & ~b).any(1) & flip
    good, bad = a.all(1), ~a.any(1)
    return ExchangeCounts(int(flip.sum()), int(repair.sum()), int(damage.sum()),
                          int((repair & damage).sum()), int(good.sum()),
                          int((~b[good]).sum()), int(bad.sum()), int(b[bad].sum()))
