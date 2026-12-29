"""Check new observations against a proposed continuous interval.

All times use the same integer display clock. No source data, prediction
policy, threshold tuning, model weights, or reference answers are needed.
"""
import argparse
from dataclasses import dataclass
from typing import Tuple

from duration_bounds import Span, decide, duration
from episode_proof import Reading, trace_path


@dataclass(frozen=True)
class Observation:
    frame: int
    value: int

    def __post_init__(self):
        if type(self.frame) is not int or self.frame < 0:
            raise ValueError("invalid time")
        if type(self.value) is not int or self.value not in (-1, 0, 1):
            raise ValueError("expect a negative, unknown or positive reading")


@dataclass(frozen=True)
class Episode:
    state: int
    start: Span
    end: Span

    def __post_init__(self):
        if type(self.state) is not int or self.state not in (-1, 1):
            raise ValueError("state must be negative or positive")
        if not isinstance(self.start, Span) or not isinstance(self.end, Span):
            raise TypeError("two brackets are required")
        if not self.start.lo < self.start.hi <= self.end.lo < self.end.hi:
            raise ValueError("invalid bracketing order")

    @property
    def duration(self):
        return duration(self.start, self.end)


@dataclass(frozen=True)
class Receipt:
    original: Episode
    result: Episode
    status: str
    added: Tuple[int, ...]
    reasons: Tuple[str, ...]
    observations: Tuple[Observation, ...]
    max_gap: int


def _ordered(seq):
    values = tuple(seq)
    if not all(isinstance(item, Observation) for item in values):
        raise TypeError("use Observation records")
    if any(a.frame >= b.frame for a, b in zip(values, values[1:])):
        raise ValueError("observations must be strictly ordered")
    return values


def check(original, first, extra=(), op="any", threshold=0):
    """Narrow closed brackets only if their observations support one change.

    Provide all original observations from the outer left to the outer right
    time, including the four edge witnesses. A shared inner witness is allowed.
    New observations may refine an edge or disprove continuity. A contradiction
    leaves the interval untouched. Exclusion applies only to this hypothesis.
    """
    if not isinstance(original, Episode):
        raise TypeError("use an Episode")
    a, b = original.start, original.end
    old, new = _ordered(first), _ordered(extra)
    paid = {u.frame for u in old}
    if not {a.lo, a.hi, b.lo, b.hi} <= paid:
        raise ValueError("missing initial endpoint")
    if any(x.frame in paid for x in new):
        raise ValueError("repeat observation")
    all_rows = tuple(sorted(old + new, key=lambda row: row.frame))
    if all_rows[0].frame != a.lo or all_rows[-1].frame != b.hi:
        raise ValueError("observation outside the original episode")
    if any(a.lo < row.frame < a.hi or b.lo < row.frame < b.hi for row in old):
        raise ValueError("initial brackets must be consecutive observations")
    reasons = []
    target = original.state

    def narrow(span, after, name):
        seq = [x for x in all_rows if span.lo <= x.frame <= span.hi]
        if any(x.value == 0 for x in seq):
            reasons.append(name + "_unknown")
        elif seq[0].value != -after or seq[-1].value != after:
            reasons.append(name + "_disagreement")
        else:
            edges = [(x, y) for x, y in zip(seq, seq[1:]) if x.value != y.value]
            if len(edges) == 1:
                left, right = edges[0]
                return Span(left.frame, right.frame)
            reasons.append(name + "_multiple_changes")
        return span

    start = narrow(a, target, "start")
    end = narrow(b, -target, "end")
    inside = {x.value for x in all_rows if a.hi < x.frame < b.lo}
    if 0 in inside:
        reasons.append("interior_unknown")
    if -target in inside:
        reasons.append("interior_disagreement")
    updated = original if reasons else Episode(target, start, end)
    status = decide(updated.start, updated.end, op, threshold)
    if status == "review":
        reasons.append("threshold_uncertain")
    if reasons and status != "exclude":
        status = "review"
    max_gap = max(y.frame - x.frame for x, y in zip(all_rows, all_rows[1:]))
    return Receipt(original, updated, status, tuple(x.frame for x in new),
                   tuple(reasons), all_rows, max_gap)


def example(seconds, op):
    """Synthetic clock, one tick per second. Receipts use observations only."""
    old = [Reading(t, state, state)
           for t, state in [(0, 1), (3, -1), (6, -1), (9, -1), (12, -1), (16, 1)]]
    trace, = (item for item in trace_path(old) if not item.is_event)
    claim = Episode(-1, trace.start, trace.end)
    first = [Observation(row.frame, row.raw) for row in old]
    extra = [Observation(1, 1), Observation(14, -1)]
    reverse = [Observation(1, 1), Observation(7, 1), Observation(14, -1)]
    return [check(claim, first, reads, op, seconds) for reads in ([], extra, reverse)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a synthetic episode audit")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--op", choices=("ge", "gt", "le", "lt", "eq"), default="ge")
    args = parser.parse_args()
    for record in example(args.seconds, args.op):
        span = record.result.duration
        print(f"{record.status:7} {span.lo:2}..{span.hi:2} s  "
              f"new={record.added}  reasons={record.reasons}")
