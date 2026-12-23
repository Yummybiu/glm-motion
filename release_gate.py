"""Frozen post-processing on the six GLM state triples. No extra observation or model call."""

from math import isfinite
from temporal_veto import evidence


def gate_scores(logits, tail_cut, fall_cut=2.0):
    """Scores >=0 recommend. Tail cutoff comes from old positives only.

    Tail is the mean of F-C in the last two frames. A candidate can also
    pass on a transient loss of C relative to unknown U. This is a hypothesis
    about held state, not proof that a particular object became airborne.
    """
    evidence(logits)
    if not isfinite(tail_cut) or not isfinite(fall_cut):
        raise ValueError("Expected finite thresholds")
    x = [c - u for c, f, u in logits]
    tail = sum(f - c for c, f, u in logits[-2:]) / 2 - tail_cut
    best = max((x[i] - x[j], -i, -j) for j in range(1, 6) for i in range(j))
    fall, ni, nj = best
    backward = max(x[j] - x[i] for j in range(1, 6) for i in range(j))
    # Extra penalty for a later frame that still has strong evidence of holding
    constrained = max(x[i] - 2 * x[j] for j in range(1, 6) for i in range(j))
    return dict(
        tail=tail,
        transient=fall - fall_cut,
        gate=max(tail, fall - fall_cut),
        bag_gate=max(tail, max(x) - min(x) - fall_cut),
        reverse_gate=max(tail, backward - fall_cut),
        conservative=max(tail, constrained),
        pair=(-ni, -nj),
    )


def tail_value(logits):
    return gate_scores(logits, 0.0)["tail"]
