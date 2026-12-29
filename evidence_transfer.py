"""Separate sensitivity to image edits, answer flips and correctness.

All logits are paired A/B choices. For each prompt the caller declares
which letter denotes the positive semantic class. A tie is inconclusive.
"""
from dataclasses import dataclass
import numpy as np


def _array(x):
    a = np.asarray(x)
    if (a.size == 0 or a.dtype.kind not in "iuf" or
            not np.isfinite(a).all()):
        raise ValueError("Expected a nonempty, finite array of real scores")
    return a.astype(np.float64)


def margins(logits, positive):
    """Convert [..., prompts, A/B] to [..., prompts] with a shared sign."""
    a = _array(logits)
    pos = np.asarray(positive)
    if (a.ndim < 2 or a.shape[-1] != 2 or pos.shape != (a.shape[-2],)
            or pos.dtype.kind not in "iu" or not np.isin(pos, [0, 1]).all()):
        raise ValueError("Supply one positive letter (A=0, B=1) per prompt")
    return (a[..., 1] - a[..., 0]) * (2 * pos.astype(int) - 1)


@dataclass(frozen=True)
class Transfer:
    count: int
    toward: int
    flips: int
    correct_pairs: int
    inconclusive: int
    mean_shift: float


def exchange(original, edited, target):
    """The edit is intended to reverse the binary label.

    target is the edited label, not the model's original decision.
    Correct pairs require both sides to be strictly correct.
    """
    x, y = _array(original), _array(edited)
    z = np.asarray(target)
    if (x.shape != y.shape or x.shape != z.shape or z.dtype.kind not in "iub"
            or not np.isin(z, [0, 1]).all()):
        raise ValueError("Use aligned pairs with one binary label each")
    sign = 2 * z.astype(int) - 1
    before, after = x * sign, y * sign
    count = lambda mask: int(np.count_nonzero(mask))
    return Transfer(x.size, count(after > before),
                    count(((before < 0) & (after > 0)) |
                          ((before > 0) & (after < 0))),
                    count((before < 0) & (after > 0)),
                    count((x == 0) | (y == 0)),
                    float(np.mean(after - before)))


def evidence_order(states):
    """Three observed states. +1 = released, -1 = held, 0 = unknown.

    Return scores for held/released/held, a release, and a pickup,
    in that order. Conservatively abstain for any unknown state.
    This evaluates visible state sequences, not continuity of identity.
    """
    s = _array(states)
    if s.ndim < 1 or s.shape[-1] != 3 or not np.isin(s, [-1, 0, 1]).all():
        raise ValueError("Need three ternary observations per question")
    a, b, c = np.moveaxis(s > 0, -1, 0)
    turn = ~a & b & ~c
    release = (~a & b) | (~b & c)
    pickup = (a & ~b) | (b & ~c)
    signed = np.where(np.stack((turn, release, pickup), -1), 1, -1)
    return np.where((s == 0).any(-1, keepdims=True), 0, signed)
