"""Recheck a small number of support scores with no further model calls.

The caller supplies a pose-selected bank. For every query session, exclude its
entire set of support scores *before* ranking conflicts or transferring beliefs.
Only the original rows are used for the second hop. Corrections are simultaneous.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from motion_support import transfer


@dataclass(frozen=True)
class Review:
    eligible: tuple
    revised: tuple
    estimates: tuple
    sources: tuple


def plan_review(bank, sessions, beliefs, query_session, count=6, *,
                policy="conflict", seed=0):
    """Return positions into the ORIGINAL support array, never a filtered offset."""
    sessions = tuple(sessions)
    n = len(sessions)
    if (not isinstance(query_session, str) or not query_session
            or any(not isinstance(s, str) or not s for s in sessions)
            or type(count) is not int or count < 0 or len(beliefs) != n
            or np.shape(bank) != (n, 3, n)):
        raise ValueError("Invalid support bank or session metadata")
    keep = np.array([i for i, s in enumerate(sessions) if s != query_session], dtype=int)
    if len(keep) < 4 or count > len(keep):
        raise ValueError("Not enough cross-session support")
    p = np.asarray([beliefs[i] for i in keep], dtype=float)
    d = np.asarray(bank, dtype=float)[keep][:, :, keep]
    groups = np.asarray(sessions)[keep]
    same = groups[:, None] == groups[None, :]
    d = np.where(same[:, None, :], np.inf, d)
    approx, src = transfer(d, p)
    if policy == "conflict":
        values = 1. - (p * approx).sum(1)
    elif policy == "uncertainty":
        values = 1. - p.max(1)
    elif policy == "random":
        values = np.array([int.from_bytes(sha256(f"{seed}/{i}".encode()).digest()[:8],
                                          "big") for i in keep], dtype=np.float64)
    else:
        raise ValueError("Unknown review criterion")
    chosen = np.argsort(-values, kind="stable")[:count]
    sources = tuple(tuple(tuple(map(int, row)) for row in keep[src[i]]) for i in chosen)
    return Review(tuple(map(int, keep)), tuple(map(int, keep[chosen])),
                  tuple(tuple(map(float, approx[i])) for i in chosen), sources)


def apply_review(d, sessions, beliefs, query_session, plan):
    """Transfer corrected supports, preserving each frame's three reference IDs."""
    n = len(sessions)
    if (not isinstance(query_session, str) or not query_session or len(beliefs) != n
            or np.ndim(d) != 3 or np.shape(d)[2] != n
            or plan.eligible != tuple(i for i, s in enumerate(sessions) if s != query_session)
            or len(set(plan.revised)) != len(plan.revised)
            or not len(plan.revised) == len(plan.estimates) == len(plan.sources)):
        raise ValueError("Incompatible query bank or plan")
    keep = np.array(plan.eligible, dtype=int)
    local = {j: i for i, j in enumerate(plan.eligible)}
    p = np.asarray([beliefs[j] for j in keep], dtype=float)
    converted = p.copy()
    for j, pred, src in zip(plan.revised, plan.estimates, plan.sources):
        if (j not in local or len(src) != 3 or any(len(row) != 3 or len(set(row)) != 3
                or any(k not in local or sessions[k] == sessions[j] for k in row)
                for row in src)):
            raise ValueError("Invalid correction provenance")
        estimated = np.mean([p[local[k]] for row in src for k in row], axis=0)
        if not np.allclose(estimated, pred, rtol=1e-10, atol=1e-12):
            raise ValueError("Stale second-hop evidence")
        converted[local[j]] = estimated
    scores, positions = transfer(np.asarray(d)[:, :, keep], converted)
    return scores, keep[positions]
