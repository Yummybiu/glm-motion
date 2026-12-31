"""Search two ordered visual relations on a sampled clock, using model scores only.

Each observation is (source_frame, pts_ticks, score_for_first, score_for_second).
Use one integer timebase per clip. No frame interpolation, labels, or device needed.
"""
from dataclasses import asdict, dataclass
import argparse
import json
import math
import sys


def _score(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError('expected a finite score')
    return x


def cyclic_margins(logits):
    """Align N left rotations, subtract the last semantic option (none), then average.

    Rows must be ordered by rotation offset, starting with the original order.
    Columns are physical answer-token positions, not semantic IDs.
    """
    n = len(logits)
    if n < 3 or any(len(row) != n for row in logits):
        raise ValueError('expected a complete square set of rotations')
    samples = [[] for _ in range(n-1)]
    for shift, row in enumerate(logits):
        none = _score(row[(n-1-shift) % n])
        for i, out in enumerate(samples):
            out.append(_score(_score(row[(i-shift) % n]) - none))
    return tuple(math.fsum(v) / n for v in samples)


@dataclass(frozen=True)
class Decision:
    status: str
    frames: tuple[int, int] | None = None
    clock: tuple[int, int] | None = None
    margins: tuple[float, float] | None = None
    priority: tuple[float, ...] | None = None
    passes: tuple[bool, bool] | None = None


def _two(a, b):
    # Keep duplicate values from DIFFERENT frames. Never use time as a tie-breaker.
    return tuple(sorted(a + b, key=lambda row: row[0], reverse=True)[:2])


class _Leads:
    """FIFO with amortized constant-time top-two summaries on a sliding window."""
    def __init__(self):
        self.inside = []
        self.outside = []

    @staticmethod
    def _push(stack, item):
        best = stack[-1][1] if stack else ()
        stack.append((item, _two(best, (item,))))

    def offer(self, item):
        self._push(self.inside, item)

    def candidates(self, first_tick):
        while self.inside or self.outside:
            if not self.outside:
                while self.inside:
                    self._push(self.outside, self.inside.pop()[0])
            if self.outside[-1][0][1] >= first_tick:
                break
            self.outside.pop()
        return _two(self.inside[-1][1] if self.inside else (),
                    self.outside[-1][1] if self.outside else ())


def ordered(samples, *, max_ticks, cut, secondary=False, prefilter=False, contrast=True):
    """One pass over increasing (frame, PTS, first, second) scored observations.

    The default requires one unique best minimum. With secondary=True compare the
    stronger endpoint only to resolve a tie in the minimum. The score for a
    fixed right endpoint is monotone in the left score, so its two best leads
    suffice to detect a tie even when both minima saturate on the right.
    """
    if type(max_ticks) is not int or max_ticks < 1:
        raise ValueError('need a positive window in ticks')
    if not isinstance(cut, (list, tuple)) or len(cut) != 2:
        raise ValueError('supply the two endpoint thresholds')
    ca, cb = map(_score, cut)
    if any(type(x) is not bool for x in (secondary, prefilter, contrast)):
        raise ValueError('policy flags must be Boolean')
    best, pair, tie = None, None, False
    leads = _Leads()
    old_frame = old_tick = None
    possible = False
    for frame, tick, raw_a, raw_b in samples:
        if type(frame) is not int or frame < 0 or type(tick) is not int:
            raise ValueError('need a nonnegative frame and an integer timestamp')
        if old_tick is not None:
            if tick <= old_tick or frame <= old_frame:
                raise ValueError('out-of-order or duplicated observation')
            possible |= tick-old_tick <= max_ticks
        old_tick, old_frame = tick, frame
        a, b = _score(raw_a), _score(raw_b)
        if contrast:
            a = _score(a-b)
            b = -a
        eligible = leads.candidates(tick-max_ticks)
        if not prefilter or raw_b > cb:
            for lead, start, src, ok in eligible:
                key = (min(lead, b),)
                if secondary:
                    key += (max(lead, b),)
                if best is None or key > best:
                    best, tie = key, False
                    pair = ((src, frame), (start, tick), (lead, b), key, (ok, raw_b > cb))
                elif key == best:
                    tie = True
        if not prefilter or raw_a > ca:
            leads.offer((a, tick, frame, raw_a > ca))
    if pair is None:
        return Decision('no_eligible_pair' if possible else 'no_pair')
    if tie:
        return Decision('tie', priority=best)
    if contrast and best[0] <= 0:
        return Decision('no_contrast', *pair)
    return Decision('review' if all(pair[-1]) else 'below_cut', *pair)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo', action='store_true', help='use a synthetic three-frame example')
    p.add_argument('--secondary', action='store_true')
    p.add_argument('--prefilter', action='store_true')
    args = p.parse_args(argv)
    if args.demo:
        obj = dict(max_ticks=150, cut=[1, 1],
                   samples=[[7, 0, 4, 1], [97, 90, 0, 6], [157, 150, 0, 8]])
    else:
        obj = json.load(sys.stdin)
        if not isinstance(obj, dict) or set(obj) != {'max_ticks', 'cut', 'samples'}:
            p.error('supply max_ticks, cut and samples as JSON on stdin')
    out = ordered(**obj, secondary=args.secondary, prefilter=args.prefilter)
    print(json.dumps(asdict(out), allow_nan=False))


if __name__ == '__main__':
    main()
