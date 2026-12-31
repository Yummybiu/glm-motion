"""Continuity checks for a two-event follow-up, using only existing samples.

These checks can withhold an answer. They do not prove physical continuity
between samples and do not rule out a short real rest.
"""
from dataclasses import dataclass

from motion_events import Proposal


@dataclass(frozen=True)
class Support:
    repeated_before: bool
    repeated_free: bool
    repeated_after: bool
    interior: bool
    repeated_action: bool
    lower_ticks: int
    clock: int

    @property
    def issues(self):
        names = ('repeated_before', 'repeated_free', 'repeated_after')
        return tuple(k for k in names if not getattr(self, k))

    @property
    def supported(self):
        return not self.issues


def support(p, *, max_gap=4):
    if (not isinstance(p, Proposal) or type(max_gap) is not int or max_gap < 1):
        raise ValueError('invalid support check')
    reel = p.clip
    a, b, j, c, d = p.points

    def adjacent(left, right):
        return (0 <= left < right < len(reel.rows)
                and reel.tick(right)-reel.tick(left) <= max_gap * reel.clock)

    before = adjacent(a-1, a) and reel.rows[a-1].held == 1
    after = adjacent(d, d+1) and reel.rows[d+1].held == 1
    again = any(b <= t <= c and adjacent(min(t, j), max(t, j))
                and reel.rows[t].score(p.target) > 0 for t in (j-1, j+1))
    return Support(before, c > b and p.window.gap <= max_gap*reel.clock,
                   after, b < j < c, again, p.window.bounds.lo, reel.clock)


def chain_issues(current, previous, *, max_gap=4):
    """Check both proposed events. Never silently substitute an older event."""
    if (not isinstance(previous, Proposal) or not isinstance(current, Proposal)
            or previous.clip != current.clip or previous.points[-1] > current.points[0]):
        raise ValueError('expected an earlier event from this recording')
    return {name: list(support(item, max_gap=max_gap).issues)
            for name, item in (('current', current), ('previous', previous))}
