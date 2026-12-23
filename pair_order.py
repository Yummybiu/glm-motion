"""Audit a dense two-picture readout. References enter only after ranking."""

from math import isfinite

from relations import undo_positions
from temporal_veto import margin
from transfer_prompts import rotations
from transfer_replay import evidence

GAP = 3


def question():
    return rotations(
        "只比较两幅图中投球者手里的那颗球。",
        "按给出的次序，第一张手还拿着它，第二张同一物体已经脱离手并清晰可见吗？物体消失、被遮挡或仅仅挥手都不能当作离手。",
        ["第一张拿着，第二张可见且脱手。", "两张没有这种变化。", "无法核实同一物体或接触状态。"],
    )


def inputs(n_frames, reverse=False):
    """Query indices in presentation order. Row i always refers to [i, i + 3]."""
    if type(n_frames) is not int or n_frames <= GAP:
        raise ValueError("Expected at least four video frames")
    return [(i + GAP, i) if reverse else (i, i + GAP) for i in range(n_frames - GAP)]


def _rank(scores):
    if not all(isfinite(x) for x in scores):
        raise ValueError("Non-finite margin")
    peak = max(scores)
    i = scores.index(peak)
    return dict(pair=[i, i + GAP], score=peak, ties=scores.count(peak), scores=scores)


def scan(n_frames, rotations_abc):
    """One 3 x 3 matrix of raw A/B/C logits per pair. Retain the first maximum."""
    if len(rotations_abc) != len(inputs(n_frames)):
        raise ValueError("One row per candidate required")
    if any(len(row) != 3 for row in rotations_abc):
        raise ValueError("Three cyclic presentations required")
    return _rank([margin(undo_positions(row)) for row in rotations_abc])


def independent(states, reverse=False):
    """Post-hoc controls. Rank the same candidates using separate single-image scores."""
    pairs = inputs(len(states), reverse)
    if any(len(row) != 3 or not all(isfinite(v) for v in row) for row in states):
        raise ValueError("Expected finite scores for contact, separation and unknown")
    balance = [c - f for c, f, u in states]
    return dict(
        drop=_rank([balance[a] - balance[b] for a, b in pairs]),
        last=_rank([states[b][1] - max(states[b][0], states[b][2]) for a, b in pairs]),
        first=_rank([states[a][0] - max(states[a][1], states[a][2]) for a, b in pairs]),
    )


def compare(forward, backward, reference):
    """Grade both directions on the original timeline. No label is assigned to reversed motion.

    Hold one displayed frame fixed and replace the other with its opposite-side
    neighbour. These probes use the reference and are diagnostic only.
    """
    f, b = forward["scores"], backward["scores"]
    left, right = reference
    n = len(f) + GAP
    if len(f) != len(b) or not (0 <= left < right < n) or right - left > GAP:
        raise ValueError("Aligned runs and reachable reference required")
    return dict(
        forward=evidence(forward["pair"], reference),
        reverse=evidence(backward["pair"], reference),
        # (r-3, r) vs (r+3, r) and (l, l+3) vs (l, l-3)
        same_last=f[right - GAP] - b[right] if GAP <= right < len(f) else None,
        same_first=f[left] - b[left - GAP] if GAP <= left < len(f) else None,
    )
