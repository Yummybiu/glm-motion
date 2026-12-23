"""Public checks for paired retrieval. Synthetic example: python release_checks.py"""

from hashlib import sha256
from math import isfinite
from transfer_replay import best_gap, ceiling, contact_drop, evidence, expand, paired


def ordered_change(states):
    """Strongest directed change over i<j, not necessarily adjacent. O(frame count)."""
    contact_drop(states)  # validate before using any values
    margins = [c - f for c, f, _ in states]
    best = float("-inf")
    high = margins[0]
    for current in margins[1:]:
        best = max(best, high - current)
        high = max(high, current)
    return best


def event_readout(logits):
    """yes/no/uncertain after mapping option rotations back into semantic order."""
    if len(logits) != 3 or not all(map(isfinite, logits)):
        raise ValueError("Expected three event logits")
    top = max(logits)
    return 2 if logits.count(top) > 1 else logits.index(top)


def triad(transition, pre, post):
    """Do not break a tie between the true transition and a non-transition."""
    if not all(map(isfinite, (transition, pre, post))):
        raise ValueError("Nonfinite ranking score")
    return int(transition > max(pre, post))


def replay(base, more, observe, select_gap=None):
    """Return chosen gap and best adjacent pair. Fetch only the newly requested frames.

    observe(frame) returns a semantic logit triple. Pass an optional selector
    (initial_indices, initial_scores) -> gap_index. No oracle or alternate branch
    is read here. For baseline-only replay the selector may return -1.
    """
    expand(base, more, -1)
    cache = {t: tuple(observe(t)) for t in base}
    first = tuple(cache[t] for t in base)
    deltas = contact_drop(first)
    j = best_gap(deltas) if select_gap is None else select_gap(tuple(base), first)
    frames = expand(base, more, j)
    for t in frames:
        if t not in cache:
            cache[t] = tuple(observe(t))
    seq = [cache[t] for t in frames]
    idx = best_gap(contact_drop(seq))
    return {
        "gap": j,
        "frames": frames,
        "pair": frames[idx : idx + 2],
        "ordered": ordered_change(seq),
    }


def retrieve_once(n_frames, observe, select_gap=None, offset=0):
    """Rank overlapping 7-view proposals, then acquire at most two new images in the winner.

    Indices are zero-based display frames. For a 25 fps video the grid spacing is
    360 ms and proposals span 2.16 seconds. Caches belong to one clip and query.
    Returns an uncalibrated ranking and an evidence pair, with no automatic yes/no.
    """
    if type(offset) is not int or offset not in (0, 3, 6):
        raise ValueError("Expected an offset of zero, three or six frames")
    if type(n_frames) is not int or n_frames < offset + 55:
        raise ValueError("No complete proposal")
    grid = list(range(offset, n_frames, 9))
    cache = {}

    def get(t):
        if t not in cache:
            cache[t] = tuple(observe(t))
        return cache[t]

    proposals = [grid[i : i + 7] for i in range(len(grid) - 6)]
    values = [ordered_change([get(t) for t in p]) for p in proposals]
    best = max(values)
    ties = [p for p, s in zip(proposals, values) if s == best]
    window = min(ties, key=lambda p: sha256(("pick|" + str(p[0])).encode()).digest())
    extra = [[t + 3, t + 6] for t in window[:-1]]
    answer = replay(window, extra, get, select_gap)
    return dict(
        **answer,
        window=(window[0], window[-1]),
        tied_starts=[p[0] for p in ties],
        unique=len(cache),
        proposals=len(values),
        coarse_score=best
    )


def source_changes(new, ref):
    """Repeated crops of the same source count as one paired unit."""
    if not new or new.keys() != ref.keys():
        raise ValueError("Use the same sources")
    diff = []
    for k in new:
        a, b = new[k], ref[k]
        if not a or len(a) != len(b) or any(v not in (0, 1) for v in [*a, *b]):
            raise ValueError("Use aligned binary outcomes for every position")
        diff.append((sum(a) - sum(b)) / len(a))
    return {
        "sources": len(diff),
        "delta": sum(diff) / len(diff),
        "won": sum(d > 0 for d in diff),
        "lost": sum(d < 0 for d in diff),
        "same": sum(d == 0 for d in diff),
    }


if __name__ == "__main__":
    base = [0, 9, 18, 27]
    extra = [[3, 6], [12, 15], [21, 24]]

    def score(t):
        return (3 if t <= 12 else -3, 0, -2)

    results = [replay(base, extra, score, lambda a, b: j) for j in range(3)]
    selected = replay(base, extra, score)

    def hits(r):
        return int(evidence(r["pair"], [12, 13])["bracket"])

    print("Selected", selected)
    print("Compared to first gap", paired([hits(selected)], [hits(results[0])]))
    print("Hindsight only", ceiling([[hits(r) for r in results]]))
