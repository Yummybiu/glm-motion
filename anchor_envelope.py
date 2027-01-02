"""Exact sensitivity of a fixed action and its enclosing sampled break.

States are -1 (no), 1 (yes), or 0 (unresolved). Consider every assignment
of the unresolved states, with no imputation prior. A qualifying anchor has
a present action, a free hand state (neither hand holding), and a grip on
each side. Use the nearest grips. Missing observations can split the break.

This is conditional on the supplied known signs. Even perfect signs on the
grid cannot establish continuity between observations.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    """One sign whose flip can change the claim with every other sign fixed.

    Each branch reports the verdict with the other unknowns still unresolved.
    Both branches may be 'maybe' for a pivotal sign.
    """
    field: str
    index: int
    negative: str
    positive: str


@dataclass(frozen=True)
class Envelope:
    # 'sure' in all completions, 'no' in none, 'maybe' in some.
    verdict: str
    # Conditional on an eligible localized anchor, before the minimum test.
    # This is the distance between the first and last free samples.
    sampled_span: tuple[int, int] | None
    probes: tuple[Probe, ...]


def _integer(value):
    if type(value) is not int or value < 0:
        raise ValueError('expected a nonnegative integer')
    return value


def _verdict(mask):
    return {1: 'no', 2: 'sure', 3: 'maybe'}[mask]


def _side(arms, opposite, minimum, pending):
    # arms: nearest grip possibilities, closest first. A blocked or open
    # endpoint has length None. All eligible lengths grow outwards.
    lengths = [x for _, x in opposite if x is not None]
    count = len(lengths)
    prefix = [0]
    ranks = []
    masks = []
    for _, x in arms:
        # Rank is the first compatible opposite endpoint. Identical ranks
        # describe identical success sets even if distances differ.
        r = count if x is None else bisect_left(lengths, minimum - x)
        ranks.append(r)
        mask = (2 if r < count else 0) | int(pending or r > 0 or count < len(opposite))
        masks.append(mask)
        prefix.append(prefix[-1] | mask)
    suffix = masks[-1]
    varied = False
    probes = []
    for j in range(len(arms) - 2, -1, -1):
        # Holding here removes every farther candidate. A negative reading
        # only removes this candidate. Earlier grips take precedence.
        varied |= ranks[j] != ranks[j + 1]
        if varied:
            probes.append(Probe('grip', arms[j][0],
                                _verdict(prefix[j] | suffix), _verdict(prefix[j + 1])))
        suffix |= masks[j]
    return suffix, probes


def bound_anchor(grip, tick, action=1, *, clock=None, proposal=None, tolerance=0, minimum=0):
    """Decide an action, optional localization and minimum sampled-span claim.

    'tick' and proposal (held, free, free, held) are *indices*. The clock
    defaults to sample indices. Supply strictly increasing integer timestamps
    for irregular sampling. Tolerance and minimum use the same units as clock.
    The proposed free core must contain tick and no grip. Each predicted
    transition midpoint must lie in its completed reference bracket enlarged
    by tolerance. No proposal means the question only concerns the anchor.
    O(n log n) time and O(n) storage, no enumeration of binary assignments.
    """
    h = tuple(grip)
    n = len(h)
    ts = tuple(range(n)) if clock is None else tuple(clock)
    if _integer(tick) >= n or len(ts) != n:
        raise ValueError('invalid anchor or clock length')
    if any(type(x) is not int or x not in (-1, 0, 1) for x in (*h, action)):
        raise ValueError('invalid sign')
    if any(_integer(x) <= (ts[i - 1] if i else -1) for i, x in enumerate(ts)):
        raise ValueError('expected strictly increasing timestamps')
    pad = 2 * _integer(tolerance)
    _integer(minimum)
    if proposal is not None:
        a, b, c, d = map(_integer, proposal)
        if not a < b <= tick <= c < d < n:
            raise ValueError('invalid proposed bracket')
    if action < 0 or h[tick] > 0:
        return Envelope('no', None, ())

    def candidates(step):
        for j in range(tick + step, n if step > 0 else -1, step):
            if h[j] < 0:
                continue
            next_free = j - step
            keep = True
            if proposal is not None:
                if step < 0:
                    mid = ts[a] + ts[b]
                    keep = j < b and 2 * ts[j] - pad <= mid <= 2 * ts[j+1] + pad
                else:
                    mid = ts[c] + ts[d]
                    keep = j > c and 2 * ts[j-1] - pad <= mid <= 2 * ts[j] + pad
            yield j, (abs(ts[next_free] - ts[tick]) if keep else None)
            if h[j] > 0:
                return
        yield None, None  # Possible open boundary. It cannot certify a break.

    left, right = list(candidates(-1)), list(candidates(1))
    ll = [t for _, t in left if t is not None]
    rr = [t for _, t in right if t is not None]
    if not ll or not rr:
        return Envelope('no', None, ())
    limits = (ll[0] + rr[0], ll[-1] + rr[-1])
    if limits[1] < minimum:
        return Envelope('no', limits, ())
    missing = (h[tick] == 0) + (action == 0)
    mask, first = _side(left, right, minimum, missing > 0)
    _, last = _side(right, left, minimum, missing > 0)
    yes = 'sure' if (missing == 1 and limits[0] >= minimum and len(ll) == len(left)
                     and len(rr) == len(right)) else 'maybe'
    if not h[tick]:
        first.append(Probe('grip', tick, yes, 'no'))
    if not action:
        first.append(Probe('action', tick, 'no', yes))
    return Envelope(_verdict(mask), limits, tuple(first + last[::-1]))
