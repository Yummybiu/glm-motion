"""Additional six-image controls. No model or video file is needed for aggregation."""

from math import isfinite
from temporal_veto import evidence, margin


def middle_reversed(frames):
    if len(frames) != 6:
        raise ValueError("Six observations required")
    return [frames[i] for i in (0, 4, 3, 2, 1, 5)]


def compare_directions(direct, strict, backward):
    """Three separate policies. Each difference/mean costs two full visual passes.

    Supply the original-prompt forward, strict forward and strict backward
    semantic logit triples. No held-out metadata enters the scoring function.
    """
    forward = margin(strict)
    rev = margin(backward)
    return dict(strict=forward, contrast=forward - rev, average=(margin(direct) + forward) / 2)


def state_contrast(states):
    """Using six cached triples, compare the falls along the two directions."""
    a = evidence(states)
    b = evidence(states[::-1])
    x = [c - f for c, f, u in states]
    return dict(
        contrast_drop=a["drop"] - b["drop"],
        endpoint_drop=x[0] - x[-1],
        endpoint_margin=a["last"] - b["last"],
    )


def leave_group_threshold(calibration, test_group):
    """One positive per development source. Exclude the evaluation source by key."""
    if (
        test_group is None
        or None in calibration
        or not all(isfinite(x) for x in calibration.values())
    ):
        raise ValueError("Expect one finite positive per named group")
    values = [x for key, x in calibration.items() if key != test_group]
    if len(values) < 2:
        raise ValueError("Two independent calibration groups required")
    return sorted(values)[1]


def phased_windows(left, right, n):
    """Return two negatives and five phase-shifted positives for a single source.

    All windows contain six equally spaced original indices. Only use these
    windows to study the reader under reference-conditioned sampling.
    """
    from veto_eval import aligned_windows

    pre, _, post = aligned_windows(left, right, n)
    s = pre[1] - pre[0]
    if right - left > s:
        raise ValueError("Boundary too uncertain for this stride")
    center = (left + right - s) // 2
    rows = [[center + (i - j) * s for i in range(6)] for j in range(5)]
    if rows[-1][0] < 0 or rows[0][-1] >= n:
        raise ValueError("Not enough context")
    return pre, rows, post


def shared_tail_pairs(first_free, n, stride=3):
    """Hold the last three pictures fixed. Only the first pair crosses the boundary.

    Assumes one release and last contact within stride of first_free.
    The two later pairs use the same time jump after release.
    """
    if not all(type(v) is int for v in (first_free, n, stride)) or stride < 1:
        raise ValueError("Integer frame numbers and a positive stride required")
    if first_free < 3 * stride or first_free + 11 * stride >= n:
        raise ValueError("Insufficient context for the two negative controls")
    pairs = []
    for start in (0, 3, 6):
        base = [first_free + (start + i) * stride for i in range(6)]
        jump = [x - 3 * stride for x in base[:3]] + base[3:]
        pairs.append((base, jump))
    return pairs
