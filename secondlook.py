"""Exploratory, post-primary stress tests. Keep original outcomes unchanged."""

from transfer_replay import best_gap, combine, contact_drop
from math import hypot


def fpn_frame(people, balls):
    """Independent largest person and highest-confidence ball, COCO boxes in xyxy form."""
    candidates = [p for p in balls if 2 <= p[2] - p[0] <= 72 and 2 <= p[3] - p[1] <= 72]
    if not candidates:
        return None
    x, y, r, b, q = max(candidates, key=lambda p: p[4])
    u, v = (x + r) / 2, (y + b) / 2
    gap = None
    if people:
        box, k = people[0]
        valid = [hypot(k[j][0] - u, k[j][1] - v) for j in (9, 10) if k[j][2] >= 0.4]
        if valid:
            gap = (min(valid) - 0.25 * (r - x + b - y)) / max(1.0, box[3] - box[1])
    return (u, v, q, gap)


def fpn_scores(values):
    scores = {k: [] for k in ("fpn_low", "fpn_track", "fpn_gap", "fpn_swing", "fpn_leave")}
    for a, b in zip(values, values[1:]):
        good = bool(a and b)
        moving = good and a[1] > b[1]
        scores["fpn_low"].append(a[1] if moving else None)
        scores["fpn_track"].append(
            (a[1] / 240 + 0.5 * (a[1] - b[1]) / 240) * (a[2] * b[2]) ** 0.5 if moving else None
        )
        valid = good and a[3] is not None and b[3] is not None
        scores["fpn_gap"].append(b[3] - a[3] if valid else None)
        scores["fpn_swing"].append((a[1] / 240 - min(1, a[3])) if a and a[3] is not None else None)
        scores["fpn_leave"].append(min(0.18 - a[3], b[3] - 0.18) if valid else None)
    return scores


def split_choice(original, branch, new_scores, mode):
    """After splitting one gap into three, return index into the full refined timeline.

    Global re-ranking may choose outside the inspected gap. Local re-ranking stays in it.
    A third option also preserves the old coarse results for every unsplit gap.
    """
    if not 0 <= branch < len(original) or len(new_scores) != len(original) + 2:
        raise ValueError("The new sequence must add two interior points")
    if mode == "global":
        return best_gap(new_scores, False)
    if mode == "local":
        j = best_gap(new_scores[branch : branch + 3], False)
        return None if j is None else branch + j
    if mode == "parent":
        # Retain the best parent even if splitting spreads its score over three gaps.
        j = best_gap(original, False)
        if j is None:
            return None
        if j == branch:
            return split_choice(original, branch, new_scores, "local")
        return j + 2 * (j > branch)
    raise ValueError("Unrecognized refinement mode")


def phase_schedule(ix, states, features, frame_pairs, posture):
    """Additional selectors for a sensitivity analysis, including two temporal controls."""
    out = fpn_scores(features)
    out["fpn_vote"] = combine(out["fpn_low"], out["fpn_track"], out["fpn_gap"], posture)
    out["fpn_prior"] = combine(
        out["fpn_track"],
        out["fpn_gap"],
        [-abs((a + b) / 2 / ix[-1] - 0.4) for a, b in zip(ix, ix[1:])],
    )
    out["glm"] = contact_drop(states)
    m = [x - y for x, y, _ in states]
    out["rm_motion"] = combine(out["glm"], [-x["gray"] for x in frame_pairs])
    out["step"] = [sum(m[:j]) / j - sum(m[j:]) / (len(m) - j) for j in range(1, len(m))]
    return out
