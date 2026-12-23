"""Six-picture search with fixed endpoints. Grade original time spans after ranking."""

from math import isfinite
from statistics import mean

from directional_readout import middle_reversed, state_contrast
from relations import undo_positions
from temporal_veto import evidence, margin


def windows(length, perturb=False):
    """Take six full frames at stride three. Do not add a final off-grid window."""
    if type(length) is not int or length < 16:
        raise ValueError("At least 16 frames required")
    ordered = [list(range(i, i + 16, 3)) for i in range(0, length - 15, 3)]
    return [middle_reversed(w) for w in ordered] if perturb else ordered


def _winner(candidates, scores):
    if len(scores) != len(candidates) or not all(isfinite(v) for v in scores):
        raise ValueError("One finite score per window required")
    peak = max(scores)
    idx = scores.index(peak)
    return dict(frames=candidates[idx], score=peak, ties=scores.count(peak), scores=scores)


def search(length, logits):
    """Supply three cyclic A/B/C logit triples per window, with either presentation order.

    Return frames in the original chronological order in both conditions.
    """
    if any(len(group) != 3 for group in logits):
        raise ValueError("Expected three presentations for each window")
    return _winner(windows(length), [margin(undo_positions(group)) for group in logits])


def controls(states):
    """Post-hoc single-image readouts ranked on exactly the same grid."""
    candidates = windows(len(states))
    last, ends, direction = [], [], []
    for w in candidates:
        s = [states[i] for i in w]
        last.append(evidence(s)["last"])
        q = state_contrast(s)
        ends.append(q["endpoint_drop"])
        direction.append(q["contrast_drop"])
    return {name: _winner(candidates, values)
            for name, values in (("last", last), ("ends", ends), ("direction", direction))}


def covers(result, reference):
    left, right = reference
    if not 0 <= left < right:
        raise ValueError("Invalid reference interval")
    f = result["frames"]
    return f[0] <= left and f[-1] >= right


def peak_window(length, samples, differences=False):
    """Post-hoc CV control on indices 0, 3, 6, ... only.

    For frame differences give the values between consecutive sampled frames.
    Choose the window whose centre is closest to the peak, breaking ties early.
    The optional return value None means there was no measurement.
    """
    grid = windows(length)
    expected = len(grid) + 5 - int(differences)
    if len(samples) != expected or any(v is not None and not isfinite(v) for v in samples):
        raise ValueError("One finite value or None per grid sample required")
    valid = [i for i, x in enumerate(samples) if x is not None]
    if not valid:
        return None
    i = max(valid, key=samples.__getitem__)
    peak = 3 * i + (1.5 if differences else 0)
    return dict(frames=min(grid, key=lambda w: abs((w[0] + w[-1]) / 2 - peak)), peak=peak)


def compare(normal, perturbed, reference):
    """Classify changes to the winning window. Only score on the original timeline."""
    a, b = normal["scores"], perturbed["scores"]
    if len(a) != len(b) or not a:
        raise ValueError("Aligned runs required")
    return dict(
        normal=covers(normal, reference),
        perturbed=covers(perturbed, reference),
        moved=normal["frames"] != perturbed["frames"],
        score_changes=sum(abs(x - y) > 1e-6 for x, y in zip(a, b)),
        positive_changes=sum((x > 0) != (y > 0) for x, y in zip(a, b)),
    )


def context(normal, perturbed, reference):
    """Post-hoc order effect inside and away from the reference, averaged per clip.

    Partially overlapping windows enter neither group. Return None when one side
    is empty. No thresholds or model parameters are fit on these diagnostics.
    """
    a, b = normal["scores"], perturbed["scores"]
    left, right = reference
    if len(a) != len(b) or not a or not 0 <= left < right:
        raise ValueError("Aligned runs and a valid interval required")
    inside, outside = [], []
    for j, (x, y) in enumerate(zip(a, b)):
        start, end = 3 * j, 3 * j + 15
        if start <= left and end >= right:
            inside.append(x - y)
        elif start > right or end < left:
            outside.append(x - y)
    if not inside or not outside:
        return None
    return dict(inside=mean(inside), outside=mean(outside),
                contrast=mean(inside) - mean(outside))
