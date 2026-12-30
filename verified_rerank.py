"""Lazy, exact top-1 decision for an explicit bounded fusion score.

A site is a position in an already permitted video interval. No labels, images,
model or timers are inspected. A reader may use a GPU batch, provided it returns
the same finite score per site as the reference exhaustive run. The guarantee
covers select / positive tie / below threshold, not relevance or a different
ranker. Use a fresh search per query, window policy and score version.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Optional


def _value(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(float(x)):
        raise ValueError("expected a finite real score")
    return float(x)


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("expected a nonnegative integer")
    return n


@dataclass(frozen=True)
class Rule:
    allowance: float
    mode: str = "correction"
    threshold: float = 0.0

    def __post_init__(self):
        if self.mode not in ("correction", "support"):
            raise ValueError("unknown rule")
        if _value(self.allowance) < 0:
            raise ValueError("negative allowance")
        _value(self.threshold)

    def upper(self, visual):
        return _value(_value(visual) + float(self.allowance))

    def score(self, visual, text):
        v, q, b = _value(visual), _value(text), float(self.allowance)
        if self.mode == "support":
            return min(self.upper(v), q)
        return _value(v + max(-b, min(b, q)))


@dataclass(frozen=True)
class Decision:
    status: str
    site: Optional[int]
    score: Optional[float]
    max_unread: Optional[float]
    reads: int
    total: int

    @property
    def exact(self):
        return self.status != "review"


class Ranking:
    """Offer positions, accept a scored prefix, and inspect the stopping proof.

    Site numbers are nonnegative, distinct original clock indices. Ordering of
    equal bounds is deterministic. A signed zero never qualifies at threshold 0.
    The same reader must be used on resume. Persist scores with a separate key
    binding the video, observation IDs, prompts, model and numeric settings.
    """

    def __init__(self, visual, rule):
        if not isinstance(rule, Rule):
            raise TypeError("expected Rule")
        self._rule = rule
        self._v = {_count(i): _value(v) for i, v in visual.items()}
        self._order = sorted(self._v, key=lambda i: (-rule.upper(self._v[i]), i))
        self._log = []
        self._top = None
        self._site = None
        self._tie = False

    @property
    def evidence(self):
        return tuple(self._log)

    def check(self):
        n, total = len(self._log), len(self._order)
        left = self._rule.upper(self._v[self._order[n]]) if n < total else None
        positive = self._top is not None and self._top > self._rule.threshold
        if not total:
            status = "empty"
        elif positive and (left is None or left < self._top):
            status = "tie" if self._tie else "selected"
        elif not positive and (left is None or left <= self._rule.threshold):
            status = "below"
        else:
            status = "review"
        return Decision(status, self._site if status == "selected" else None,
                        self._top if status in ("tie", "selected") else None,
                        left, n, total)

    def offer(self, width=1):
        if not _count(width):
            raise ValueError("batch size must be positive")
        if self.check().exact:
            return ()
        n = len(self._log)
        return tuple(self._order[n:n + width])

    def accept(self, rows):
        # Validate the entire response before advancing even one position.
        clean = []
        for site, value in rows:
            if _count(site) not in self._v:
                raise ValueError("site outside allowed clock")
            x = _value(value)
            score = self._rule.score(self._v[site], x)
            if score > self._rule.upper(self._v[site]):
                raise ValueError("score exceeded declared bound")
            clean.append((site, x, score))
        if not clean or tuple(x[0] for x in clean) != self.offer(len(clean)):
            raise ValueError("expected the next distinct bound-ordered prefix")
        for i, x, score in clean:
            if self._top is None or score > self._top:
                self._top, self._site, self._tie = score, i, False
            elif score == self._top:
                self._tie = True
            self._log.append((i, x))

    def run(self, reader, *, limit=None, batch=1):
        """Spend at most limit *additional* reads. reader(ids) returns a mapping."""
        if not _count(batch):
            raise ValueError("batch size must be positive")
        left = len(self._order) if limit is None else _count(limit)
        while left:
            ids = self.offer(min(batch, left))
            if not ids:
                break
            scores = reader(ids)
            if (len(scores) != len(ids) or any(type(i) is not int for i in scores)
                    or set(scores) != set(ids)):
                raise ValueError("reader response keys differ from request")
            self.accept((i, scores[i]) for i in ids)
            left -= len(ids)
        return self.check()
