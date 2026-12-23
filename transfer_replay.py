"""One extra look. Deterministic policies on cached, time-ordered observations.

The selector receives only the initial frame and gap descriptors. The final reader
sees a re-sorted, expanded sequence. Neither receives ground truth. Separate the
two before running the same reader with every acquisition policy.
"""

from math import isfinite, comb
from statistics import mean


def expand(base, choices, branch):
    """Check that every action has two distinct interior frames in its own gap."""
    if (
        len(base) < 2
        or len(choices) != len(base) - 1
        or type(branch) is not int
        or not -1 <= branch < len(choices)
    ):
        raise ValueError("Invalid sampling plan or branch")
    for a, b, extra in zip(base, base[1:], choices):
        if len(extra) != 2 or not a < extra[0] < extra[1] < b:
            raise ValueError("Interior points must split their own interval")
    return sorted(list(base) + ([] if branch == -1 else list(choices[branch])))


def best_gap(scores, fallback=True):
    """Pick the largest valid score. Break ties toward the middle, then earlier."""
    if not scores or any(x is not None and not isfinite(x) for x in scores):
        raise ValueError("Expected finite scores or explicit missing readings")
    valid = [i for i, x in enumerate(scores) if x is not None]
    if not valid:
        return (len(scores) - 1) // 2 if fallback else None
    return max(valid, key=lambda j: (scores[j], -abs(2 * j - len(scores) + 1), -j))


def ranks(scores):
    """Within-clip mid-ranks. Missing readings abstain from a vote."""
    valid = [v for v in scores if v is not None]
    if len(valid) < 2:
        return [0.0] * len(scores)
    return [
        0.0 if x is None else sum((int(x > y) - int(x < y)) for y in valid) / (len(valid) - 1)
        for x in scores
    ]


def combine(*rows):
    if not rows or len(set(map(len, rows))) != 1:
        raise ValueError("Unaligned signals")
    return [mean(a) for a in zip(*map(ranks, rows))]


def contact_drop(values):
    if len(values) < 2 or any(len(r) != 3 or not all(map(isfinite, r)) for r in values):
        raise ValueError("Need contact, free, unknown logits per frame")
    t = [x - y for x, y, _ in values]
    return [a - b for a, b in zip(t, t[1:])]


def gap_scores(frames, pairs, domain):
    """Descriptors use no absolute times, frame IDs, nominal camera or clip length.

    U: low and then rising wrist relative to ipsilateral hip, normalized by box height.
    Missing paired detections do not turn into a release. S: presence, grip, skin,
    motion and local appearance. CLIP is deliberately kept outside the CV votes.
    """
    if len(frames) < 2 or len(pairs) != len(frames) - 1 or domain not in ("u", "s"):
        raise ValueError("Incorrect observation dimensions")
    both = list(zip(frames, frames[1:]))
    out = {k: [p[k] for p in pairs] for k in ("gray", "flow", "change")}
    out["orb"] = [1 - p["match"] for p in pairs]
    out["relation"] = contact_drop([x["state"] for x in frames])
    out["clip"] = [a["clip"] - b["clip"] for a, b in both]
    if domain == "s":
        out["hand"] = [a["grip"] - b["grip"] for a, b in both]
        out["skin"] = [abs(a["skin"] - b["skin"]) for a, b in both]
        out["cv"] = combine(*(out[k] for k in ("gray", "flow", "orb", "skin", "hand")))
    else:
        for sensor in ("lane", "baseline", "detector"):
            pts = [(a[sensor], b[sensor]) for a, b in both]
            out[sensor] = [
                a[1] if a and b and a[0] < b[0] and a[1] > b[1] else None for a, b in pts
            ]
            out[sensor + "_sym"] = [a[1] if a and b and a[1] > b[1] else None for a, b in pts]
        out["low"] = [x["detector"][1] if x["detector"] else None for x in frames[:-1]]
        out["pose"] = [
            max(
                (
                    u + 0.6 * (u - v)
                    for u, v in zip(a["wrist"], b["wrist"])
                    if u is not None and v is not None
                ),
                default=None,
            )
            for a, b in both
        ]
        out["gap"] = [
            b["dist"] - a["dist"] if None not in (a["dist"], b["dist"]) else None for a, b in both
        ]
        out["cv"] = combine(*(out[k] for k in ("gray", "flow", "pose", "detector_sym", "gap")))
    return out


def select(scores, choice_logits):
    n = len(choice_logits)
    if n < 2 or any(len(x) != n for x in scores.values()):
        raise ValueError("Missing gap")
    fixed = {f"fixed_{j}": j for j in range(n)}
    auto = {k: best_gap(v) for k, v in scores.items()}
    return dict(base=-1, **fixed, **auto, direct=best_gap(choice_logits))


def hand_rule(frames, pairs, end):
    """Frozen binary controls. Positive score predicts release. No video labels."""
    if not pairs or len(frames) != len(pairs) + 1:
        raise ValueError("Expected consecutive observations")
    a, b = frames[0], frames[-1]
    peak = max([x["gray"] for x in pairs] + [1.0])
    motion = max(x["change"] for x in pairs)
    delta = (a["skin"] - b["skin"]) / (0.03 + a["skin"] + b["skin"])
    hand = max(x["grip"] for x in frames) - b["grip"]
    returned = min(end["gray"] / peak, 1.5)
    # A hand remaining closed and returning to the first view count against release.
    return dict(
        last_hand=0.5 - b["present"],
        skin_loss=delta,
        change_end=returned - 0.65,
        hand_loss=hand - 0.35,
        stillness=motion - 0.05,
        heuristic=(
            0.6 * delta
            + 0.5 * (hand - b["grip"])
            + 0.4 * (returned - 0.65)
            + 0.3 * (0.5 - b["present"])
            - 0.8 * (motion < 0.05)
        ),
    )


def evidence(pair, reference, tolerance=4, span=8):
    """Both endpoints refer to observed evidence; times here are integer display frames."""
    l, r = reference
    if l >= r or span <= 0 or tolerance < 0:
        raise ValueError("Invalid reference")
    if pair is None:
        return dict(hit=False, bracket=False, error=None)
    a, b = pair
    if a >= b:
        raise ValueError("Expected a pair in chronological order")
    error = abs((a + b - l - r) / 2)
    return dict(hit=error <= tolerance, bracket=(a <= l and b >= r and b - a <= span), error=error)


def paired(new, ref):
    """New wins and losses, including a descriptive two-sided exact sign test."""
    if not new or len(new) != len(ref) or any(x not in (0, 1) for x in [*new, *ref]):
        raise ValueError("Aligned binary outcomes required")
    w = sum(a > b for a, b in zip(new, ref))
    l = sum(a < b for a, b in zip(new, ref))
    n = w + l
    return dict(
        size=len(new),
        correct=sum(new),
        baseline=sum(ref),
        won=w,
        lost=l,
        p=min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2**n),
    )


def ceiling(cells):
    """Hindsight over extra looks only; never send the winning branch to a policy."""
    if (
        not cells
        or not cells[0]
        or len(set(map(len, cells))) != 1
        or any(x not in (0, 1) for row in cells for x in row)
    ):
        raise ValueError("Binary outcome matrix required")
    return dict(
        any=sum(map(any, cells)),
        always=sum(map(all, cells)),
        never=sum(not any(x) for x in cells),
        uniform=mean(mean(row) for row in cells),
    )
