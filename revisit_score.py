"""Paired, two-position diagnostic for an offline video index. Standard library only.

A is the earlier option on the first pass, the later option on the second.
The choice function deliberately cannot see future image logits or reference labels.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Optional, Tuple


@dataclass(frozen=True)
class Margins:
    """Raw logit(A) - logit(B) for normal and reversed option assignment."""
    normal: float
    reversed: float

    def __post_init__(self):
        if not (isfinite(self.normal) and isfinite(self.reversed)):
            raise ValueError("Both logit differences must be finite")

    def first(self) -> bool:
        # Exact ties go to the second alternative, never to the desired label.
        return self.normal > self.reversed


@dataclass(frozen=True)
class Observation:
    frame: int
    holds: bool

    def __post_init__(self):
        if type(self.frame) is not int or self.frame < 0:
            raise ValueError("Expected an absolute nonnegative frame")
        if type(self.holds) is not bool:
            raise ValueError("Unknown evidence cannot be used as a known state")


@dataclass(frozen=True)
class Verdict:
    possible: bool
    reached: bool
    recommended: Optional[int]
    joint: bool


def select(plan: Margins, early: int, late: int) -> int:
    if type(early) is not int or type(late) is not int or not 0 <= early < late:
        raise ValueError("Order two distinct time points")
    return early if plan.first() else late


def score(reference: Tuple[Observation, Observation], want_hold: bool,
          selected: int, readout: Margins) -> Verdict:
    """One selected frame, one reader. Absence is limited to the two candidates."""
    a, b = reference
    if a.frame >= b.frame or type(selected) is not int or selected not in (a.frame, b.frame):
        raise ValueError("Selected frame must be a legal endpoint")
    if type(want_hold) is not bool:
        raise ValueError("Expected a binary query")
    possible = any(r.holds == want_hold for r in reference)
    reached = (a if selected == a.frame else b).holds == want_hold
    sent = readout.first() == want_hold
    return Verdict(possible, reached, selected if sent else None,
                   reached if sent else not possible)


def changes(before, after):
    """Inputs map the identical query IDs to Verdict objects."""
    if before.keys() != after.keys():
        raise ValueError("Missing or additional evaluation rows")
    totals = dict(positive=0, negative=0, gained=0, lost=0, added_fp=0, removed_fp=0)
    for k, old in before.items():
        new = after[k]
        if new.possible != old.possible:
            raise ValueError("Reference set changed")
        if old.possible:
            totals["positive"] += 1
            totals["gained"] += new.joint and not old.joint
            totals["lost"] += old.joint and not new.joint
        else:
            totals["negative"] += 1
            totals["added_fp"] += old.joint and not new.joint
            totals["removed_fp"] += new.joint and not old.joint
    return totals


if __name__ == "__main__":
    refs = (Observation(30, True), Observation(90, False))
    reader = {30: Margins(2, -1), 90: Margins(-1, 2)}
    baseline, active = {}, {}
    for q, policy in [(True, Margins(1, -2)), (False, Margins(-1, 2))]:
        j = select(policy, 30, 90)
        active[q] = score(refs, q, j, reader[j])
        baseline[q] = score(refs, q, 90, reader[90])
    print("Synthetic two-query example", changes(baseline, active))
