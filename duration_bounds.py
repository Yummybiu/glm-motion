"""Audit uncertainty for a duration query on discrete video frames.

Both events are localized to *closed* integer ranges. Ranges describe which
source frame could be the event, not an error distribution and not an FPS.
The database is expected to have established the correct pairing first.
"""
from dataclasses import dataclass
from typing import Optional, Tuple


def _frame(n):
    if type(n) is not int or n < 0:
        raise ValueError("expected a nonnegative integer frame")
    return n


@dataclass(frozen=True)
class Span:
    lo: int
    hi: int

    def __post_init__(self):
        if _frame(self.hi) < _frame(self.lo):
            raise ValueError("reversed interval")

    def observed(self, t, happened):
        """Update a single transition given its true state at frame t.

        'happened' means event_frame <= t, independent of transition direction.
        This is only valid for one correctly bracketed transition.
        """
        if type(happened) is not bool or not self.lo <= _frame(t) < self.hi:
            raise ValueError("probe must split the current span")
        return Span(self.lo, t) if happened else Span(t + 1, self.hi)


def duration(start, end):
    """Range of possible durations in frames, conditional on end >= start."""
    if end.hi < start.lo:
        raise ValueError("events cannot be in that order")
    return Span(max(0, end.lo - start.hi), end.hi - start.lo)


def compare(bounds, op, threshold):
    """All possible values meet the filter, none meet it, or some do."""
    t = _frame(threshold)
    lo, hi = bounds.lo, bounds.hi
    if op == "any" and t == 0:
        return "match"
    if op == "lt":
        yes, no = hi < t, lo >= t
    elif op == "le":
        yes, no = hi <= t, lo > t
    elif op == "eq":
        yes, no = lo == hi == t, t < lo or t > hi
    elif op == "ge":
        yes, no = lo >= t, hi < t
    elif op == "gt":
        yes, no = lo > t, hi <= t
    else:
        raise ValueError("invalid filter")
    return "match" if yes else "exclude" if no else "review"


def decide(start, end, op="any", threshold=0):
    """Check order even when the filter cannot reject a duration.

    If either order is possible, keep the candidate for manual review.
    """
    result = compare(duration(start, end), op, threshold)
    return "review" if end.lo < start.hi else result


@dataclass(frozen=True)
class Probe:
    event: str
    at: int
    branches: Tuple[str, str]


def split(start, end, op="any", threshold=0) -> Optional[Probe]:
    """Propose one bisection on the wider undecided endpoint.

    Return None if already decided. The receipt reports both possible decisions
    in order (event already happened, event still pending). It makes no claim
    about the reliability or usefulness of a new observation.
    """
    if decide(start, end, op, threshold) != "review":
        return None
    if start.hi - start.lo >= end.hi - end.lo:
        key, span = "start", start
    else:
        key, span = "end", end
    at = (span.lo + span.hi) // 2
    outcomes = []
    for bit in (True, False):
        v = span.observed(at, bit)
        a, b = (v, end) if key == "start" else (start, v)
        if b.hi < a.lo:
            outcomes.append("order_conflict")
        else:
            outcomes.append(decide(a, b, op, threshold))
    return Probe(key, at, tuple(outcomes))
