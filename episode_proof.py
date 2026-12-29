"""Audit time-localized changes against the observations used to infer them.

The state trajectory may be smoothed. A trace preserves raw disagreements and
sampling gaps, even when both endpoints pass a duration filter. This module
does not infer that a physical condition held between two observations.
"""
from dataclasses import dataclass
from typing import Tuple

from duration_bounds import Span, duration, decide


def _state(value, allow_unknown=False):
    valid = (-1, 0, 1) if allow_unknown else (-1, 1)
    if type(value) is not int or value not in valid:
        raise ValueError("invalid state")
    return value


@dataclass(frozen=True)
class Reading:
    frame: int
    raw: int
    path: int

    def __post_init__(self):
        if type(self.frame) is not int or self.frame < 0:
            raise ValueError("expected a nonnegative integer frame")
        _state(self.path)
        _state(self.raw, True)


@dataclass(frozen=True)
class Trace:
    kind: str
    start: Span
    end: Span
    internal: Tuple[int, ...]
    conflicts: Tuple[int, ...]
    unknown: Tuple[int, ...]
    max_gap: int

    @property
    def is_event(self):
        return self.start == self.end

    @property
    def bounds(self):
        if self.is_event:
            raise ValueError("an event has no duration")
        return duration(self.start, self.end)

    def review_reasons(self, op="any", frames=0, gap_limit=None):
        if gap_limit is not None and (type(gap_limit) is not int or gap_limit < 1):
            raise ValueError("invalid gap_limit")
        if self.is_event:
            if op != "any" or type(frames) is not int or frames != 0:
                raise ValueError("cannot apply a duration filter to an event")
            passed = "match"
        else:
            passed = decide(self.start, self.end, op, frames)
        reasons = []
        if self.conflicts:
            reasons.append("observations_disagree")
        if self.unknown:
            reasons.append("unknown_observation")
        if gap_limit is not None and self.max_gap > gap_limit:
            reasons.append("large_gap")
        if passed == "review":
            reasons.append("threshold_uncertain")
        if passed == "exclude":
            return "exclude", tuple(reasons)
        return ("review" if reasons else "match"), tuple(reasons)


def trace_path(readings):
    """Trace one ordered clip. Do not join snippets across camera or time gaps.

    raw=-1 means negative, 0 unknown and +1 positive. path must be binary.
    Endpoints are the two observations bracketing a change. Internal frames
    are observations *inside* the proposed state, including the two inner
    endpoints. Conflicts and unknowns cover both outer endpoints as well.
    """
    seq = tuple(readings)
    if not seq or any(not isinstance(v, Reading) for v in seq):
        raise ValueError("one nonempty sequence of readings is required")
    if any(a.frame >= b.frame for a, b in zip(seq, seq[1:])):
        raise ValueError("frames must be strictly increasing")

    def bracket(j):
        return Span(seq[j - 1].frame, seq[j].frame)

    def proof(kind, j, k):
        window = seq[j - 1:k + 1]
        return Trace(kind, bracket(j), bracket(k),
                     tuple(x.frame for x in seq[j:k]),
                     tuple(x.frame for x in window if x.raw == -x.path),
                     tuple(x.frame for x in window if x.raw == 0),
                     max(b.frame - a.frame for a, b in zip(window, window[1:])))

    last = None
    result = []
    for i in range(1, len(seq)):
        if seq[i].path == seq[i - 1].path:
            continue
        if last is not None:
            kind = "negative" if seq[last].path < 0 else "positive"
            result.append(proof(kind, last, i))
        result.append(proof("rise" if seq[i].path > 0 else "fall", i, i))
        last = i
    return tuple(result)
