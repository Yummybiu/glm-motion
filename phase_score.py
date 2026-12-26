"""Paired single-frame video QA evaluation. Frame indices are relative to the same repetition.
The evaluator receives phase windows and reference states independently of the selector.
"""
from dataclasses import dataclass
from statistics import mean


def pick(logits):
    """Undo left-cyclic option rotations, average logits, first index wins exact ties."""
    from math import isfinite
    n = len(logits)
    if n < 2 or any(len(row) != n or not all(map(isfinite, row)) for row in logits):
        raise ValueError("Expected one square finite array per choice")
    scores = [mean(row[(i - rot) % n] for rot, row in enumerate(logits)) for i in range(n)]
    best = max(scores)
    return scores.index(best), scores.count(best) > 1


def nearest(frames, desired):
    if len(frames) != 3 or not frames[0] < frames[1] < frames[2]:
        raise ValueError("Expected three strictly increasing times")
    return min(range(3), key=lambda i: (abs(frames[i] - desired), abs(i - 1), i))


@dataclass(frozen=True)
class Reference:
    left: int
    center: int
    right: int
    answer: int

    def __post_init__(self):
        if not (0 <= self.left <= self.center <= self.right and self.answer in (0, 1)):
            raise ValueError("Invalid target or interval")


def grade(ref, frame, state, prediction):
    """Score the chosen time, the answer and whether this frame actually supports it."""
    if frame < 0 or state not in (0, 1) or prediction not in (0, 1):
        raise ValueError("Expected absolute or relative nonnegative frame and binary values")
    timed = ref.left <= frame <= ref.right
    support = timed and state == ref.answer
    answer = prediction == ref.answer
    return dict(time=int(timed), support=int(support), answer=int(answer),
                local=int(prediction == state), timed_answer=int(timed and answer),
                joint=int(support and answer), error=abs(frame - ref.center))


def paired(left, right):
    """Both maps must be keyed by the same unique (recording, repetition, question) IDs."""
    if not left or left.keys() != right.keys():
        raise ValueError("Paired evaluation requires identical keys")
    if any(x not in (0, 1) for d in (left, right) for x in d.values()):
        raise ValueError("Expected binary scores")
    wins = sum(left[k] > right[k] for k in left)
    losses = sum(left[k] < right[k] for k in left)
    return dict(n=len(left), wins=wins, losses=losses, delta=(wins - losses) / len(left))
