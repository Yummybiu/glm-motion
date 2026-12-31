"""Independent corroborating pictures for an already selected interval.

Free notes for a paid wrist index: there is no new observation of a hidden
time here. Never use these pictures to retime a result or clear a conflict.
"""
from dataclasses import dataclass
import math
from motion_events import Proposal, ROLES


def _check_bound(value):
    if type(value) is not int or not 1 <= value <= 4:
        raise ValueError('maximum transition length must be one to four seconds')


def transitions(proposal, limit=4):
    """All pairs of observations per change, closest to the original first.

    Do not cross a raw or smoothed reversal on an extension. Original
    disputes inside a proposal remain available in the original window.
    The limit is a duration in source ticks, not a row count.
    """
    if not isinstance(proposal, Proposal):
        raise ValueError('expected a checked proposal')
    _check_bound(limit)
    reel = proposal.clip
    a, b, i, c, d = proposal.points

    def side(outer, inner, step):
        def track(start, stop, delta, state, reference):
            for j in range(start, stop, delta):
                if abs(reel.tick(j) - reel.tick(reference)) > limit * reel.clock:
                    break
                if reel.rows[j].held != state or (reel.path and reel.path[j] != (state == 1)):
                    break
                yield j

        ex = tuple(track(outer, -1 if step == 1 else len(reel.rows), -step, 1, inner))
        inside = tuple(track(inner, i + step, step, -1, outer))
        pairs = [(r, s) for r in ex for s in inside
                 if abs(reel.tick(r) - reel.tick(s)) <= reel.clock*limit]
        if not pairs:
            raise ValueError('original transition exceeds requested limit')
        pairs.sort(key=lambda t: (abs(reel.tick(t[0])-reel.tick(t[1])),
                                  abs(t[0]-outer), abs(t[1]-inner)))
        return tuple(pairs)

    return side(a, b, 1), side(d, c, -1)


@dataclass(frozen=True)
class Support:
    """A second view of two transitions. Intentionally carries no duration verdict."""
    primary: Proposal
    points: tuple[int, int, int, int, int]
    limit: int = 4

    def __post_init__(self):
        left, right = transitions(self.primary, self.limit)
        if (type(self.points) is not tuple or len(self.points) != 5
                or any(type(v) is not int for v in self.points)):
            raise ValueError('require five integer positions')
        a, b, i, c, d = self.points
        if i != self.primary.at or (a, b) not in left or (d, c) not in right:
            raise ValueError('support must preserve the action and both transitions')

    @property
    def additional(self):
        return tuple(sorted(set(self.points) - set(self.primary.points)))

    def as_dict(self):
        p = self.primary
        return dict(original=p.as_dict(), purpose='transition_review_only',
                    limit_seconds=self.limit, extra_index_positions=list(self.additional),
                    corroborating={k: p.clip.location(i) for k, i in zip(ROLES, self.points)})


def supplement(proposal, policy='one', *, signal=None, limit=4):
    """Choose from already indexed observations. Higher signal favors holding.

    'one' aims for a single extra sample on each side. In ties prefer
    coverage of the outer (holding) side, then the shorter span.
    'signal' chooses the largest positive-minus-negative contrast.
    """
    if policy not in ('original', 'one', 'outer', 'inner', 'far', 'signal'):
        raise ValueError('unrecognized support policy')
    left, right = transitions(proposal, limit)
    if policy == 'signal':
        if (type(signal) not in (tuple, list) or len(signal) != len(proposal.clip.rows)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in signal)):
            raise ValueError('one finite scalar per indexed time required')
    elif signal is not None:
        raise ValueError('unused signal')

    def choose(opts):
        first, second = opts[0]
        if policy == 'original':
            return (first, second)
        if policy == 'signal':
            return max(opts, key=lambda lr: signal[lr[0]]-signal[lr[1]])
        if policy == 'far':
            return max(opts, key=lambda lr: abs(proposal.clip.tick(lr[0])-proposal.clip.tick(lr[1])))
        o, n = int(policy != 'inner'), int(policy != 'outer')
        # Never move an endpoint by two grid cells to compensate for the other.
        def cost(lr):
            x, y = abs(lr[0]-first), abs(lr[1]-second)
            return abs(x-o)+abs(y-n), abs(x-o)
        return min(opts, key=cost)

    a, b = choose(left)
    d, c = choose(right)
    return Support(proposal, (a, b, proposal.at, c, d), limit)
