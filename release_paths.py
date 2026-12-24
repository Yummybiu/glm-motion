"""Offline diagnostics. All inputs are ordered; no labels enter the predictor."""
from itertools import combinations
from math import exp, isfinite
from relations import undo_positions
from temporal_veto import evidence


def unique_winner(values):
    if len(values) != 3 or not all(isfinite(x) for x in values):
        raise ValueError("Three finite values required")
    return values.index(max(values)) if values.count(max(values)) == 1 else None


def read_votes(abc):
    """Align each cyclic permutation. Softmax is conditional on the three letters."""
    if len(abc) != 3:
        raise ValueError("Three cyclic prompts required")
    scores = undo_positions(abc)
    rows = [[v[(j - r) % 3] for j in range(3)] for r, v in enumerate(abc)]
    # Keep ties separate; do not count a tied top as an affirmative vote.
    picks = [unique_winner(v) for v in rows]
    probs = []
    for v in rows:
        w = [exp(x - max(v)) for x in v]
        probs.append([x / sum(w) for x in w])
    avg = [sum(col) / 3 for col in zip(*probs)]
    majority = next((i for i in range(3) if picks.count(i) >= 2), None)
    return dict(logits=unique_winner(scores), probability=unique_winner(avg),
                majority=majority, votes=picks, scores=list(scores),
                yes=scores[0] - max(scores[1:]), contrast=scores[0] - scores[1])


def relation_scores(states):
    """Single-image cache, same six readings. Two alternative paths share observations."""
    if len(states) != 6 or any(len(v) != 3 or not all(isfinite(x) for x in v) for v in states):
        raise ValueError("Six finite contact, free, unknown triples required")
    contact = [c - max(f, u) for c, f, u in states]
    free = [f - max(c, u) for c, f, u in states]
    # Require both a held frame before the gap and another after it.
    triples = [(min(contact[i], free[j], contact[k]), (i, j, k))
               for i, j, k in combinations(range(6), 3)]
    triple, frames = max(triples, key=lambda v: v[0])
    ends = sum(f - c for c, f, _ in states[-2:]) / 2
    ordered = evidence(states)
    return dict(tail=ends, last=free[-1], ends=min(contact[0], free[-1]),
                peak=max(free), ordered=ordered["ordered"], unordered=ordered["unordered"],
                triple=triple, triple_frames=frames,
                bag=min(sorted(contact)[-2], max(free)))


def alternatives(states, tail_cut):
    """The calibrated tail passes ties. A new contact/free/contact witness must win strictly."""
    if not isfinite(tail_cut):
        raise ValueError("Finite tail cut required")
    r = relation_scores(states)
    tail = r["tail"] >= tail_cut
    triple = r["triple"] > 0
    visible = any(f > u for c, f, u in states[-2:])
    return dict(tail=tail, dual=tail or triple, strict=(tail and visible) or triple,
                bag=tail or r["bag"] > 0)


def layouts(frames):
    """Each entry is an independent intervention with its own input budget."""
    if len(frames) != 6:
        raise ValueError("Six inputs required")
    return dict(path=list(frames), scramble=[frames[i] for i in (0, 4, 3, 2, 1, 5)],
                copy=[frames[-1]] * 6)


def direction_check(pairs, rule="logits"):
    """Order: P,R / R,P / previous,P / P,previous / R,next / next,R / P,P / R,R."""
    if len(pairs) != 8 or rule not in ("logits", "probability", "majority"):
        raise ValueError("Eight aligned readings and a known rule required")
    f, r, *ctrl = [p[rule] for p in pairs]
    s = [p["yes"] for p in pairs]
    return dict(forward=f == 0, reverse=r == 0, yes_both=f == r == 0,
                exclusive=f == 0 and r == 1, repeat=sum(x == 0 for x in ctrl[4:]),
                noncross=sum(x == 0 for x in ctrl[:4]),
                positive=s[0] > s[1], fixed_last=s[0] > s[5],
                beat_controls=s[0] > max(s[2:]))


def prompt_scores(abc):
    """Alternative path question. Column 2 means no confirmed release."""
    a, b, c = read_votes(abc)["scores"]
    return dict(path=max(a, b) - c, persistent=a - c, catch=b - c)


def calibration(positives, keep=43):
    if not 1 <= keep <= len(positives) or not all(isfinite(x) for x in positives):
        raise ValueError("Invalid calibration positives")
    return sorted(positives, reverse=True)[keep - 1]


def retrospective_cut(normal, catches, keep_normal):
    """Diagnostic only. Highest inclusive cut keeping every catch and enough other positives."""
    if not catches or not all(isfinite(x) for x in catches):
        raise ValueError("Finite catch scores required")
    return min(min(catches), calibration(normal, keep_normal))


def state_code(states):
    """Top class in each frame. Preserve ties, discard confidence."""
    relation_scores(states)
    return "".join({0: "C", 1: "F", 2: "U", None: "?"}[unique_winner(r)] for r in states)


def collision_floor(catches, negatives):
    """Minimum false positives for any deterministic code-only rule keeping all catches.

    Each argument is an iterable of six-frame clips with three logits per frame.
    The bound uses test labels for analysis, never for making recommendations.
    """
    from collections import Counter

    positive = Counter(map(state_code, catches))
    other = Counter(map(state_code, negatives))
    if not positive or not other:
        raise ValueError("Both groups must be present")
    common = positive.keys() & other.keys()
    return dict(shared_codes=len(common), catches=sum(positive[k] for k in common),
                forced_fp=sum(other[k] for k in common))


def rank_interval(positive, negative, seed=1224, draws=10000):
    """AUC difference for two readers. Paired bootstrap within positive and negative clips."""
    import numpy as np

    x, y = (np.asarray(g, dtype=np.float64) for g in (positive, negative))
    if (not isinstance(draws, int) or draws < 1 or
            any(a.ndim != 2 or not len(a) or a.shape[1] != 2 or not np.isfinite(a).all() for a in (x, y))):
        raise ValueError("A nonempty list of two scores per clip and positive draw count required")
    diff = x[:, None, :] - y[None, :, :]
    wins = (diff > 0).astype(float) + 0.5 * (diff == 0)
    rng = np.random.default_rng(seed)

    def sample(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=draws) / n

    u, w = sample(len(x)), sample(len(y))
    a, b = (wins[:, :, j] for j in (0, 1))
    delta = (u @ a * w).sum(1) - (u @ b * w).sum(1)
    return [float(a.mean() - b.mean()), *np.quantile(delta, [.025, .975]).tolist()]


def descriptors(frames):
    """Six unit RGB features or centered contact/free/unknown triples per clip."""
    import numpy as np

    def norm(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    x = np.asarray(frames, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 6 or not len(x) or not x.shape[-1] or not np.isfinite(x).all():
        raise ValueError("Expected an array of shape [clips, 6, features]")
    a = norm(x)
    distances = np.stack([1.0 - (a[:, i] * a[:, j]).sum(1) for i, j in combinations(range(6), 2)], 1)
    return dict(raw=norm(x.reshape(len(x), -1)),
                delta=norm(np.diff(x, axis=1).reshape(len(x), -1)), geometry=norm(distances))


def reference_margins(library, labels, queries, k=5):
    """Use the same examples, descriptors and per-class lookup for both modalities."""
    import numpy as np

    classes = ("real", "drop", "catch", "hide", "fake")
    y = np.asarray(labels)
    if (not isinstance(k, int) or k < 1 or y.shape != (len(library),) or
            set(y) != set(classes) or any((y == z).sum() < k for z in classes)):
        raise ValueError("Each reference must have a label, with at least k per class")
    if not len(queries):
        raise ValueError("Empty query set")
    result = {}
    for metric, a in descriptors(np.concatenate([library, queries])).items():
        sims = a[len(y):] @ a[:len(y)].T
        scores = np.stack([np.sort(sims[:, y == z], axis=1)[:, -k:].mean(1) for z in classes], 1)
        result[metric] = scores[:, :3].max(1) - scores[:, 3:].max(1)
    return result
