"""Use cross-session agreement to prioritize a second GLM observation."""
import numpy as np
from motion_support import transfer
from rotation_reader import canonical, conditional


def review_order(bank, chosen, beliefs, policy="disagreement"):
    """Rank support *positions* using only initial evidence and support-pool poses.

    A source may occur multiple times across a clip's three frame lookups.
    Exposure counts those occurrences on the pool, excluding deployment queries.
    """
    matrix = np.asarray(bank, dtype=float)
    chosen = tuple(chosen)
    if (matrix.ndim != 3 or matrix.shape[0] != matrix.shape[2]
            or len(set(chosen)) != len(chosen)
            or any(type(j) is not int or not 0 <= j < len(matrix) for j in chosen)):
        raise ValueError("Expected a square support pool with unique indices")
    if not np.isposinf(matrix[np.arange(len(matrix)), :, np.arange(len(matrix))]).all():
        raise ValueError("Exclude self and same-session supports before prioritizing")
    p = np.asarray(beliefs, dtype=float)
    estimates, refs = transfer(matrix[:, :, chosen], p)
    disagreement = 1. - (estimates[list(chosen)] * p).sum(1)
    exposure = np.bincount(refs.ravel(), minlength=len(chosen))
    options = {"disagreement": disagreement, "uncertainty": 1. - p.max(1),
               "exposure": exposure, "impact": exposure * disagreement}
    if policy not in options:
        raise ValueError("Unknown review policy")
    return tuple(map(int, np.argsort(-options[policy], kind="stable")))


def revisit(bank, chosen, read_row, extra, *, policy="disagreement",
            second="alternate", offset=3, feedback_shift=0):
    """Observe the initial view once per clip, plan, then read exactly extra rows.

    The provider takes (support index, alternate-view bool, rotation offset).
    Extra observations replace neither the identity nor the query frames.
    """
    chosen = tuple(chosen)
    if (type(extra) is not int or not 0 <= extra <= len(chosen)
            or second not in ("alternate", "rotate")
            or type(feedback_shift) is not int or type(offset) is not int or offset < 1
            or policy not in ("disagreement", "uncertainty", "exposure", "impact")
            or len(set(chosen)) != len(chosen)
            or any(type(j) is not int or not 0 <= j < len(bank) for j in chosen)):
        raise ValueError("Invalid review request")
    raw = [canonical(read_row(j, False, 0), 0) for j in chosen]
    beliefs = np.asarray([conditional(row) for row in raw])
    rank = review_order(bank, chosen, np.roll(beliefs, feedback_shift, axis=0), policy)
    extra_ids = rank[:extra]
    for i in extra_ids:
        turn = offset if second == "rotate" else 0
        other = canonical(read_row(chosen[i], second == "alternate", turn), turn)
        if len(other) != len(raw[i]):
            raise ValueError("Incompatible class vocabulary")
        beliefs[i] = conditional(tuple((a + b) * .5 for a, b in zip(raw[i], other)))
    return beliefs, extra_ids
