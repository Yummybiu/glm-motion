"""Strict paired retrieval diagnostics. Ties never count as a correct strict ranking."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PairedRanking:
    groups: int
    first: int
    second: int
    both: int
    ties_first: int
    ties_second: int
    all_pairwise_win: int
    exclusive_assignment: int
    assignment_ties: int
    same_best: int


def audit(scores, labels):
    """[groups, candidates, questions=2]. Each group needs both exclusive cases.

    Positive/negative separation uses every candidate. Assignment compares
    the sum of a correct pairing with the swapped sum on exclusive cases.
    This diagnostic uses known labels and is not an inference policy.
    """
    v, truth = np.asarray(scores), np.asarray(labels)
    if (v.shape != truth.shape or v.ndim != 3 or v.shape[-1] != 2
            or v.shape[0] == 0 or v.shape[1] < 2):
        raise ValueError("Use matching, nonempty group by candidate by two arrays")
    if (v.dtype.kind not in "iuf" or not np.isfinite(v).all()
            or truth.dtype.kind not in "iub" or not np.isin(truth, [0, 1]).all()):
        raise ValueError("Expected finite scores and binary labels")
    v = v.astype(np.float64)
    mask = truth.astype(bool)
    exclusive = mask & ~mask[..., ::-1]
    if not exclusive.any(1).all():
        raise ValueError("Need at least one exclusive example for each question")
    pos = np.where(mask, v, np.inf).min(1)
    neg = np.where(~mask, v, -np.inf).max(1)
    good = pos > neg
    pairwise = (v[:, :, None, :] > v[:, None, :, :])
    valid = mask[:, :, None, :] & ~mask[:, None, :, :]
    delta = v[..., 0] - v[..., 1]
    lower = np.where(exclusive[..., 0], delta, np.inf).min(1)
    upper = np.where(exclusive[..., 1], delta, -np.inf).max(1)
    best = v == v.max(1, keepdims=True)
    same = best.all(-1).any(-1) & (best.sum(1) == 1).all(-1)
    n = lambda x: int(np.count_nonzero(x))
    return PairedRanking(len(v), n(good[:, 0]), n(good[:, 1]), n(good.all(-1)),
                         n(pos[:, 0] == neg[:, 0]), n(pos[:, 1] == neg[:, 1]),
                         n(pairwise & valid), n(lower > upper), n(lower == upper), n(same))
