"""Budgeted visual verification for transitions among three candidate clips.

Input: a target class and ordered pose-neighbour votes for each clip.
No query-time access to a full class table or future GLM scores is required.
The caller supplies a function that returns class logits for ONE clip.
"""
from dataclasses import dataclass
from math import isfinite, log
from sequence_metrics import unrotate


def _probs(p):
    p = tuple(p)
    if len(p) != 3 or any(not isfinite(x) or not 0 <= x <= 1 for x in p):
        raise ValueError("Need three valid target probabilities")
    return p


def distribution(probs):
    """Independent Bernoulli membership in the target class, in list order."""
    a, b, c = _probs(probs)
    x, y = (1 - a) * b, (1 - b) * c
    return (x, y, max(0., 1 - x - y))


def utility(probs):
    """Optimistic expected improvement from observing a single membership bit.

    Each tuple is (expected improvement in Bayes accuracy, expected total
    variation from the prior). The verifier need not be perfect in reality.
    """
    p = _probs(probs)
    base = distribution(p)
    result = []
    for i, v in enumerate(p):
        branches = [distribution(p[:i] + (bit,) + p[i + 1:]) for bit in (0, 1)]
        acc = (1 - v) * max(branches[0]) + v * max(branches[1])
        change = v * (1 - v) * sum(abs(a - b) for a, b in zip(*branches))
        result.append((round(max(0., acc - max(base)), 12), round(change, 12)))
    return tuple(result)


def pose_prior(votes, classes):
    """Three nearest labels, nearest first. One total symmetric pseudo-count."""
    votes = tuple(votes)
    if (type(classes) is not int or classes < 2 or len(votes) != 3
            or any(type(v) is not int or not 0 <= v < classes for v in votes)):
        raise ValueError("Expected three in-range neighbour indices")
    return tuple((votes.count(i) + 1 / classes) / 4 for i in range(classes))


def pose_choice(votes, classes):
    pose_prior(votes, classes)
    return max(votes, key=votes.count)


def _scores(values, n):
    values = tuple(values)
    if len(values) != n or not all(isfinite(v) for v in values):
        raise ValueError("Invalid visual scores")
    return values


def aligned_logits(rotations):
    """Map rotated option logits back to class order, then take their mean."""
    if len(rotations) < 2:
        raise ValueError("At least two classes required")
    return tuple(unrotate(rotations)[1])


def combine(votes, visual, classes, fusion=True):
    prior = pose_prior(votes, classes)
    scores = _scores(visual, classes)
    logits = tuple(s + (log(p) if fusion else 0.) for p, s in zip(prior, scores))
    return max(range(classes), key=logits.__getitem__)


def _check_target(target, classes):
    if type(target) is not int or not 0 <= target < classes:
        raise ValueError("Unknown target class")


def plan(neighbours, target, classes=6, policy="value"):
    if len(neighbours) != 3:
        raise ValueError("Need three ordered candidates")
    _check_target(target, classes)
    priors = [pose_prior(v, classes) for v in neighbours]
    p = tuple(row[target] for row in priors)
    entropy = [round(-sum(q * log(q) for q in row), 12) for row in priors]
    values = utility(p)
    if policy == "value":
        i = max(range(3), key=lambda i: (*values[i], entropy[i]))
    elif policy == "target":
        i = max(range(3), key=lambda i: round(p[i] * (1 - p[i]), 12))
    elif policy == "entropy":
        i = max(range(3), key=entropy.__getitem__)
    elif type(policy) is int and policy in (0, 1, 2):
        i = policy
    else:
        raise ValueError("Unsupported selection policy")
    return i, p, values


def transition(labels, target):
    """0, 1, or 2 for the first edge, second edge or no transition."""
    if len(labels) != 3 or target is None or any(x is None for x in labels):
        raise ValueError("Missing observations cannot certify absence")
    return next((j for j in range(2) if labels[j] != target and labels[j + 1] == target), 2)


@dataclass(frozen=True)
class Clip:
    key: str
    start: int
    end: int
    frames: tuple
    neighbours: tuple

    def validate(self, classes):
        if (not isinstance(self.key, str) or not self.key or type(self.start) is not int
                or type(self.end) is not int or not 0 <= self.start <= self.end):
            raise ValueError("Invalid source interval")
        if (len(self.frames) != 3 or any(type(f) is not int or not self.start <= f <= self.end
                                          for f in self.frames)
                or tuple(sorted(self.frames)) != tuple(self.frames)):
            raise ValueError("Expected three ordered in-segment observations")
        pose_prior(self.neighbours, classes)


def retrieve(clips, target, read_visual, classes=6, policy="value", fusion=True):
    """Query on already segmented clips. Only one callback invocation per query.

    The callback receives the selected clip ID and the exact sampled frames.
    Intervals and source keys are provenance, never features for selection.
    """
    if len(clips) != 3 or len({c.key for c in clips}) != 3:
        raise ValueError("Need three distinct candidate clips")
    for c in clips:
        c.validate(classes)
    votes = [c.neighbours for c in clips]
    selected, p, values = plan(votes, target, classes, policy)
    old = tuple(pose_choice(x, classes) for x in votes)
    c = clips[selected]
    scores = _scores(read_visual(c.key, c.frames), classes)
    labels = list(old)
    labels[selected] = combine(c.neighbours, scores, classes, fusion)
    y = transition(labels, target)
    selected_clips = clips[y:y + 2] if y < 2 else ()
    return dict(verified=c.key, verified_frames=c.frames, picked=selected, target_prior=p,
                expected_gain=tuple(v[0] for v in values), prior_labels=old, labels=tuple(labels),
                before=transition(old, target), choice=y,
                segments=tuple((x.key, x.start, x.end) for x in selected_clips),
                evidence=tuple((x.key, x.frames, "visual+pose" if x is c and fusion else
                                "visual" if x is c else "pose") for x in clips))
