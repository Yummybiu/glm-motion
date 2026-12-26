"""Six observed frames, one requested object. No object names or action labels enter the CV rules."""
from itertools import combinations
from math import dist, isfinite
from relations import contact_margins
from release_paths import read_votes
from temporal_veto import strongest


def locate(states):
    """Choose the ordered contact/free pair with the largest weaker margin."""
    if len(states) != 6:
        raise ValueError("Six state readings required")
    score, held, free = strongest(*zip(*(contact_margins(s) for s in states)))
    return dict(accept=score > 0, score=score, held=held, free=free)


def joint(abc):
    """Options in semantic order: no evidence, first separation in 2-3, in 4-6."""
    votes = read_votes(abc)
    winner = votes["logits"]
    return dict(accept=winner in (1, 2), score=-votes["yes"], region=winner)


def first_pair(states):
    """Earliest positive ordered witness; no localization if it is absent."""
    if len(states) != 6:
        raise ValueError("Six state readings required")
    c, f = zip(*(contact_margins(s) for s in states))
    for j in range(1, 6):
        i = max(range(j), key=lambda n: c[n])
        if min(c[i], f[j]) > 0:
            return dict(accept=True, held=i, free=j)
    return dict(accept=False, held=None, free=None)


def support(indices, reference):
    """Zero-based input slots within a conservative visible interval, with context."""
    if len(indices) != 6 or indices[0] < 0 or any(i >= j for i, j in zip(indices, indices[1:])):
        raise ValueError("Six distinct increasing frame indices required")
    held, start, end, caught = reference
    if not 0 <= held < start <= end or (caught is not None and end >= caught):
        raise ValueError("Expected held, visible separation interval and optional return")
    if indices[0] > held or (caught is not None and indices[-1] < caught):
        return []
    return [i for i, t in enumerate(indices) if start <= t <= end]


def matches(pred, indices, reference):
    slots = support(indices, reference)
    if not slots or not pred["accept"]:
        return False
    if "region" in pred:
        return pred["region"] == (1 if slots[0] <= 2 else 2)
    return (0 <= pred["held"] < pred["free"] and pred["free"] in slots
            and indices[pred["held"]] <= reference[0])


def paired(rows):
    """One row per clip. First and second predictions refer to the two queries."""
    count = dict(switch=0, quiet=0, main_tp=0, main_fp=0, other_fp=0,
                 ranks_first=0, ranks_tied=0, ranks_second=0, positives=0, negatives=0)
    for positive, a, b in rows:
        first, other = a["accept"], b["accept"]
        count["other_fp"] += int(other)
        if positive:
            count["positives"] += 1
            count["switch"] += int(first and not other)
            count["main_tp"] += int(first)
            x, y = a["score"], b["score"]
            if not isfinite(x) or not isfinite(y):
                raise ValueError("Expected finite ranking scores")
            count["ranks_first" if x > y else "ranks_second" if x < y else "ranks_tied"] += 1
        else:
            count["negatives"] += 1
            count["quiet"] += int(not first and not other)
            count["main_fp"] += int(first)
    count["both"] = count["switch"] + count["quiet"]
    return count


def track_rules(frames, boxes, hands, *, include_nearest=False):
    """Per-target CV diagnostics. Full RGB and boxes in pixel units, hands in MediaPipe order."""
    import numpy as np
    if len(frames) != 6 or len(boxes) != 6 or len(hands) != 6:
        raise ValueError("Expected six aligned inputs")
    x = np.asarray(frames)
    if x.ndim != 4 or x.shape[-1] != 3 or x.dtype != np.uint8:
        raise ValueError("Six uint8 RGB images required")
    h, w = x.shape[1:3]
    hist, center, tip, wrist = {}, {}, {}, {}
    for i, box in enumerate(boxes):
        if box is None:
            continue
        l, t, r, b = box
        if not (0 <= l < r < w and 0 <= t < b < h):
            raise ValueError("Expected an in-frame target box")
        center[i] = ((l+r)/2, (t+b)/2)
        bins = (x[i, t:b+1, l:r+1] // 64).reshape(-1, 3) @ [16, 4, 1]
        hist[i] = np.bincount(bins, minlength=64) / bins.size
        if not len(hands[i]):
            continue
        pts = np.asarray(hands[i], dtype=float)
        if pts.shape != (len(pts), 21, 2) or not np.isfinite(pts).all():
            raise ValueError("Expected a list of 21-point hands")
        fingers = pts[:, [4, 8, 12, 16, 20], :]
        residual = fingers - np.clip(fingers, [l, t], [r, b])
        tip[i] = float(np.linalg.norm(residual, axis=-1).min()) / w
        wrist[i] = min(dist(center[i], p) for p in pts[:, 0]) / w

    def peak(xs):
        return max(xs, default=-1.)

    def rule(score, cut):
        return dict(accept=bool(score >= cut), score=float(score))

    def separation(missing):
        for i, j in combinations(center, 2):
            if i not in tip:
                continue
            if j in tip:
                yield min(.03-tip[i], tip[j]-.06)
            elif missing:
                yield .03-tip[i]

    rules = dict(
        appear=rule(int(0 not in center and bool(center)), 1),
        move=rule(peak(dist(center[i], center[j])/w for i, j in combinations(center, 2)), .1),
        color=rule(peak(.5*abs(hist[i]-hist[j]).sum() for i, j in combinations(center, 2)), .5),
        hand=rule(peak(separation(False)), 0),
        missing=rule(peak(separation(True)), 0),
        relative=rule(peak(wrist[j]-wrist[i] for i, j in combinations(wrist, 2)), .1),
    )
    if include_nearest:
        rules["nearest"] = rule(-min(tip.values(), default=2.), -.03)
    return rules


def early_ranks(frames, tracks, hands):
    """Compare two four-frame tracks without using either of the last two frames."""
    if len(tracks) != 2 or any(len(t) != 4 for t in tracks) or len(hands) != 4 or len(frames) != 4:
        raise ValueError("Expected four observations and two tracks")
    # Pad absent slots to reuse the single-target six-slot diagnostics.
    scores = [track_rules([*frames, frames[0], frames[0]], [*t, None, None], [*hands, [], []],
                          include_nearest=True)
              for t in tracks]
    ranks = {}
    for key in ("move", "color", "nearest", "appear"):
        a, b = [s[key]["score"] for s in scores]
        ranks[key] = None if a == b else int(b > a)
    return ranks


def hand_descriptor(hands, width, height):
    """At most two hands, x-sorted at the wrist. Constant bias distinguishes missing frames."""
    import numpy as np
    if not all(isfinite(t) and t > 0 for t in (width, height)) or len(hands) > 2:
        raise ValueError("Positive image dimensions and at most two hands required")
    v = np.zeros(87, dtype=float)
    v[0] = 1.
    if len(hands):
        pts = np.asarray(hands, dtype=float)
        if pts.shape != (len(hands), 21, 2) or not np.isfinite(pts).all():
            raise ValueError("21 finite 2D points per hand required")
        for j, p in enumerate(sorted(pts, key=lambda z: z[0, 0])):
            start = 1 + 43*j
            v[start] = 1.
            v[start+1:start+43] = ((p / [width, height]) / np.sqrt(21.)).ravel()
    return v / np.linalg.norm(v)


def combine_features(first, second):
    """Concatenate independently normalized frame descriptors in identical temporal order."""
    import numpy as np
    a, b = (np.asarray(x, dtype=float) for x in (first, second))
    if a.ndim != 3 or a.shape[1] != 6 or b.ndim != 3 or a.shape[:2] != b.shape[:2]:
        raise ValueError("Expected two aligned collections of six observations per video")
    if not all(x.shape[2] and np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Expected finite frame features")
    return np.concatenate([x / np.maximum(1e-12, np.linalg.norm(x, axis=2, keepdims=True))
                           for x in (a, b)], axis=2)


def position_baselines(features):
    """One-based returned slots, not class decisions. No model output or labels used."""
    import numpy as np
    a = np.asarray(features, dtype=float)
    if a.ndim != 2 or a.shape[0] != 6 or not np.isfinite(a).all():
        raise ValueError("Expected six finite frame descriptors")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Each frame must have a nonzero descriptor")
    u = a / norms

    def best(values):
        return int(np.argmax(values)) + 2 if max(values) > 1e-9 else None

    return dict(change=best([1 - u[j-1] @ u[j] for j in range(1, 6)]),
                interior=best([min(1 - u[j] @ u[t] for t in (0, 5)) for j in range(1, 5)]))
