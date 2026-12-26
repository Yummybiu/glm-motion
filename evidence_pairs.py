"""Separate following a measurement from answering a question about a real video.

Use integer subpixel units to preserve exact ties. Pass externally measured
facts only. Reference video answers and the selector never enter the prompts.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable


def relation(wrist: int, boundary: int) -> int:
    """Image y grows downward. A tie belongs to the upper class (0)."""
    if type(wrist) is not int or type(boundary) is not int:
        raise TypeError("Expected integer subpixel measurements")
    return int(wrist > boundary)


def option_margin(ab):
    """Return score(lower) - score(upper) after undoing two option orders."""
    if len(ab) != 2 or any(len(row) != 2 for row in ab):
        raise ValueError("Two binary orders required")
    if not all(isfinite(x) for row in ab for x in row):
        raise ValueError("Non-finite logit")
    (up0, low0), (low1, up1) = ab
    return ((low0 - up0) + (low1 - up1)) / 2


def contrast(normal, swapped):
    """Cancel a fixed option preference. Swapped input exchanges x and y.

    Requires one additional two-order read of the same image and question.
    If the two numbers coincide, identical prompts give a zero difference.
    """
    return int(option_margin(normal) > option_margin(swapped))


def fixed_order_contrast(normal, swapped, lower_index=1):
    """Two next-token scores per input pair with a fixed option order.

    Each argument contains the two option logits from one forward example.
    Use the same frame and question, interchanging the two values only.
    Neither input may contain the wrist value of a different frame.
    """
    if lower_index not in (0, 1):
        raise ValueError("An option index is either zero or one")
    if any(len(x) != 2 or not all(map(isfinite, x)) for x in (normal, swapped)):
        raise ValueError("Require two finite logits from each read")
    other = 1 - lower_index
    return int(normal[lower_index] - normal[other] >
               swapped[lower_index] - swapped[other])


@dataclass(frozen=True)
class EvidencePair:
    key: str
    expected: int
    alternative: int
    original: int
    changed: int

    def __post_init__(self):
        if not self.key:
            raise ValueError("Missing question key")
        if any(v not in (0, 1) for v in
               (self.expected, self.alternative, self.original, self.changed)):
            raise ValueError("Binary states required")

    def flags(self):
        should_flip = self.expected != self.alternative
        flipped = self.original != self.changed
        first = self.original == self.expected
        second = self.changed == self.alternative
        return dict(should_flip=int(should_flip), flipped=int(flipped),
                    before_ok=int(first), after_ok=int(second),
                    both_ok=int(first and second),
                    both_wrong=int(not first and not second),
                    lost=int(first and not second), fixed=int(not first and second))


def summarize(rows: Iterable[EvidencePair]):
    """Do not count a consistently wrong answer as a successful control."""
    seen = set()
    totals = {k: dict(n=0, flipped=0, before_ok=0, after_ok=0,
                      both_ok=0, both_wrong=0, lost=0, fixed=0)
              for k in ("change", "same")}
    for row in rows:
        if row.key in seen:
            raise ValueError("Duplicate question key")
        seen.add(row.key)
        flags = row.flags()
        group = totals["change" if flags.pop("should_flip") else "same"]
        group["n"] += 1
        for k, v in flags.items():
            group[k] += v
    if not seen:
        raise ValueError("Empty comparison")
    return totals
