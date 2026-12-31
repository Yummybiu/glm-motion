"""One source and one question at a time. Review a ranked candidate without
silently replacing its action or borrowing an interval from another attempt.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Callable, Iterable, Optional, Tuple


@dataclass(frozen=True)
class Candidate:
    before: int
    start: int
    action: int
    end: int
    after: int
    score: float

    def __post_init__(self):
        if any(type(f) is not int for f in self.frames):
            raise ValueError('Use absolute integer frame numbers')
        if not 0 <= self.before < self.start <= self.action <= self.end < self.after:
            raise ValueError('Action must be inside its own interval')
        if type(self.score) not in (int, float) or not isfinite(self.score):
            raise ValueError('Invalid score')

    @property
    def frames(self):
        return self.before, self.start, self.action, self.end, self.after


@dataclass(frozen=True)
class Evidence:
    action: int
    observed: int
    contradicts: bool

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.action, self.observed)):
            raise ValueError('Invalid times')
        if type(self.contradicts) is not bool:
            raise ValueError('Provide an explicit decision')


@dataclass(frozen=True)
class Review:
    candidate: Optional[Candidate]
    reason: str
    used: Tuple[Evidence, ...]


def twice(normal: float, reversed_order: float) -> bool:
    """Raw A-B margins. A means counterevidence on pass one, B on pass two."""
    if not isfinite(normal) or not isfinite(reversed_order):
        raise ValueError('Invalid margins')
    return normal > 0 and reversed_order < 0


def review(candidates: Iterable[Candidate], probe: Callable[[Candidate], Evidence],
           *, budget: int) -> Review:
    """Only call probe on a unique current leader. One call costs one review.
    When paid reviews run out, identify the unreviewed fallback explicitly.
    A proposal always needs verification before making a claim of fact.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError('Invalid budget')
    ranked = sorted(candidates, key=lambda x: -x.score)
    if len(set(c.action for c in ranked)) != len(ranked):
        raise ValueError('Ambiguous binding for action frame')
    used = []
    for i, current in enumerate(ranked):
        if current.score <= 0:
            break
        if i+1 < len(ranked) and ranked[i+1].score == current.score:
            return Review(None, 'tied', tuple(used))
        if len(used) >= budget:
            return Review(current, 'unreviewed', tuple(used))
        observation = probe(current)
        if not isinstance(observation, Evidence) or observation.action != current.action:
            raise ValueError('Evidence belongs to another action')
        used.append(observation)
        if not observation.contradicts:
            return Review(current, 'not_excluded', tuple(used))
    return Review(None, 'no_candidate', tuple(used))
