"""Two ways to retain true releases using only cached GLM observations."""

from math import isfinite
from release_gate import gate_scores
from temporal_veto import evidence, margin


def rescue_scores(states, tail_cut, ordered_cut, peak_cut, direct=None):
    """Use nonnegative scores. Rescue uses only the independent states.
    Checked requires one extra six-image pass. Neither tracks object identity.
    """
    if not all(isfinite(t) for t in (ordered_cut, peak_cut)):
        raise ValueError("Expected finite calibration cutoffs")
    stats = evidence(states)
    tail = gate_scores(states, tail_cut)["tail"]
    joint = stats["ordered"] - ordered_cut
    out = dict(
        rescue=max(tail, joint),
        any_order=max(tail, stats["unordered"] - ordered_cut),
        opposite=max(tail, stats["reverse"] - ordered_cut),
        any_free=max(tail, stats["peak"] - peak_cut),
        last_two=tail,
    )
    if direct is not None:
        out["checked"] = max(tail, min(joint, margin(direct) - 1.0))
        out["check_without_order"] = max(tail, margin(direct) - 1.0)
        out["check_without_tail"] = min(joint, margin(direct) - 1.0)
    return out
