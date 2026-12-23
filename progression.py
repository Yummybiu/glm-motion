"""Relative change is evaluated separately from absolute state classification."""

from math import isfinite


def transition_score(states, method):
    """Four signed scores, larger means contact. Incomplete evidence is not separation."""
    if len(states) != 4 or not all(x is None or isfinite(x) for x in states):
        raise ValueError("Need four finite or explicitly absent readings")
    if method not in ("ends", "middle", "contrast"):
        raise ValueError("Unknown transition operator")
    a, b, c, d = states
    need = {"ends": (a, d), "middle": (b, c), "contrast": (a, b, c, d)}[method]
    if any(x is None for x in need):
        release = -1e6
    elif method == "ends":
        release = a - d
    elif method == "middle":
        release = b - c
    else:
        release = b - c - ((a - b) + (c - d)) / 2
    follow = -max(states) if None not in states else -1e6
    return release, follow
