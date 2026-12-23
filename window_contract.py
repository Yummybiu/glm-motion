"""Frozen 4 x 8 moment retrieval contract. Timing uses integer microseconds.

make_slots and propose are label-blind. Only audit_reach, miss_capacity and
evaluate accept time annotations. Reachability alone is not retrieval.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

SECOND = 1_000_000
WIDTHS = tuple(750_000 << i for i in range(9))


def us(value):
    if isinstance(value, bool) or not isfinite(value):
        raise ValueError("invalid timestamp")
    a = value * SECOND
    if abs(a - round(a)) > 1e-5:
        raise ValueError("expected timestamps to microsecond precision")
    return round(a)


def validate_time(times):
    if (len(times) == 0 or times[0] < 0 or any(type(t) is not int for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("expected increasing integer timestamps")


def overlap(span, other):
    return max(0, min(span[1], other[1]) - max(span[0], other[0]))


def width(span):
    return span[1] - span[0]


def ratio_at_least(a, b, num, den):
    return (num + den) * overlap(a, b) >= num * (width(a) + width(b))


def compatible(a, b):
    # Source proposal stage rejects starts at a distance <= .6 of equal widths.
    if width(a) == width(b) and 5 * abs(a[0] - b[0]) <= 3 * width(a):
        return False
    return not ratio_at_least(a, b, 55, 100)


def four(times, span):
    """Nearest PTS to (1,3,5,7)/8 with ties going to the earlier sample."""
    indices = []
    for k in (1, 3, 5, 7):
        target = span[0] + width(span) * k // 8
        j = min(bisect_left(times, target), len(times) - 1)
        if j and target - times[j - 1] <= times[j] - target:
            j -= 1
        indices.append(j)
    return tuple(indices)


@dataclass(frozen=True)
class Slot:
    anchor: tuple
    role: str
    starts: tuple

    def place(self, start):
        return (start, start + width(self.anchor))


def make_slots(end, anchors, policy="fixed4"):
    """Eight anchors in original file order. Keep each original fallback legal.

    Every replacement respects all seven original anchors. At selection time
    also reject conflicts with accepted replacements, by decreasing score gain.
    """
    if policy not in ("fixed4", "free4"):
        raise ValueError("unknown movement policy")
    if type(end) is not int or len(anchors) != 8:
        raise ValueError("eight spans and integer end required")
    anchors = tuple(tuple(x) for x in anchors)
    if any(len(a) != 2 or any(type(t) is not int for t in a) or a[0] < 0
           or a[1] > end or width(a) not in WIDTHS for a in anchors):
        raise ValueError("invalid anchor")
    order = sorted(range(8), key=lambda i: width(anchors[i]))
    slots = []
    for i, a in enumerate(anchors):
        w = width(a)
        step = max(SECOND // 4, w // 4)
        if a[0] % step:
            raise ValueError("anchor off grid")
        pos = order.index(i) + 1
        role = "keep" if pos % 2 == 0 else ("global" if pos in (1, 5) else "local")
        if policy == "free4":
            role = "global"
        radius = {"keep": 0, "local": w, "global": end}[role]
        lo = max(0, (a[0] - radius + step - 1) // step)
        hi = min(end - w, a[0] + radius) // step
        # Distinct scales differ by at least a factor of two. Their tIoU
        # cannot reach .55, so only equal-width neighbours can block starts.
        peers = [b for j, b in enumerate(anchors) if j != i and width(b) == w]
        starts = tuple(t for t in range(lo * step, (hi + 1) * step, step)
                       if all(5 * abs(t - p[0]) > 3 * w for p in peers))
        if a[0] not in starts:
            raise ValueError("anchor violates spacing or bounds")
        slots.append(Slot(a, role, starts))
    return tuple(slots)


def validate_run(slots, spans):
    """Validate the fixed budget, frozen widths, admissible starts and spacing."""
    if len(slots) != 8 or len(spans) != 8:
        raise ValueError("eight candidates required")
    for i, (slot, span) in enumerate(zip(slots, spans)):
        if (len(span) != 2 or any(type(v) is not int for v in span)
                or span[0] not in slot.starts or tuple(span) != slot.place(span[0])
                or not all(compatible(span, s) for s in spans[:i])):
            raise ValueError(f"invalid placement at position {i}")
    if sum(tuple(s) != k.anchor for s, k in zip(spans, slots)) > 4:
        raise ValueError("at most four starts may move per file")


def require_complete(files, times, features):
    """Require one aligned, finite query signal per selected file, including distractors."""
    if (len(files) != 4 or len(set(files)) != 4 or set(features) != set(files)
            or not set(files).issubset(times)):
        raise ValueError("all four distinct file signals are required")
    for u in files:
        validate_time(times[u])
        row = features[u]
        if len(row) != len(times[u]) or not all(isfinite(v) for v in row):
            raise ValueError("missing or invalid signal values")


def check_decision(times, observed, last_visible, target, decision, mode, elapsed=0):
    """Enforce an information cutoff on logged reads, not unlogged code behaviour.

    Times are microseconds. last_visible and target are indices. decision is the
    stream clock at decision start; elapsed includes compute and dispatch.
    """
    validate_time(times)
    if (mode not in ("anticipate", "revisit") or type(decision) is not int
            or type(elapsed) is not int or elapsed < 0 or len(observed) == 0
            or any(type(i) is not int or not 0 <= i < len(times)
                   for i in (*observed, target, last_visible))
            or len(set(observed)) != len(observed) or target in observed
            or max(observed) != last_visible or times[last_visible] > decision):
        raise ValueError("inconsistent observation record")
    if mode == "anticipate" and decision + elapsed >= times[target]:
        raise ValueError("the decision must finish before the requested frame")
    if mode == "revisit" and decision < times[target]:
        raise ValueError("a revisit requires a past or present frame")


def _contrast(times, signal):
    """Same closed-interval semantic contrast as the archived retrieval code."""
    if len(signal) != len(times) or not all(isfinite(v) for v in signal):
        raise ValueError("missing or invalid signal values")
    sums = [0.]
    for value in signal:
        sums.append(sums[-1] + float(value))

    def average(a, b):
        lo, hi = bisect_left(times, a), bisect_right(times, b)
        return (sums[hi] - sums[lo]) / max(1, hi - lo)

    def score(a, b):
        half = (b - a) // 2
        return average(a, b) - .55 * average(a - half, b + half)
    return score


def _ranks(values):
    # Shared percentile ranks, equal values stay tied. Constant signals are neutral.
    rounded = [round(float(v), 10) for v in values]
    ordered = sorted(rounded)
    return [(bisect_left(ordered, v) + bisect_right(ordered, v)) / (2 * len(values))
            for v in rounded]


def propose(times, slots, semantic, temporal=None):
    """Offline start selection, no labels. Missing whole-file time signal = semantic only."""
    validate_time(times)
    appearance = _contrast(times, semantic)
    motion = _contrast(times, temporal) if temporal is not None else None
    out = [slot.anchor for slot in slots]
    moves = []
    for pos, slot in enumerate(slots):
        if slot.role == "keep":
            continue
        choices = [slot.place(t) for t in slot.starts]
        x = _ranks([appearance(*a) for a in choices])
        y = _ranks([motion(*a) for a in choices]) if motion else [0.5] * len(x)
        # Rank improvements against the slot's own anchor, never across query labels.
        old = slot.starts.index(slot.anchor[0])
        for i, candidate in enumerate(choices):
            gain = round((x[i] + y[i]) - (x[old] + y[old]), 12)
            if gain > 0:
                moves.append((-gain, abs(candidate[0] - slot.anchor[0]), pos, candidate))
    used = set()
    for _, _, pos, candidate in sorted(moves):
        if pos in used or any(not compatible(candidate, b) for j, b in enumerate(out) if j != pos):
            continue
        out[pos] = candidate
        used.add(pos)
        if len(used) == 4:
            break
    validate_run(slots, out)
    return tuple(out)


def plan_query(files, times, anchors, semantic, temporal=None, policy="fixed4"):
    """One offline query with exactly four sources. Partial scores are an error.

    temporal=None is the all-semantic control. For matched comparisons every
    branch must provide a complete aligned signal. No implicit fill or deletion.
    """
    require_complete(files, times, semantic)
    if set(anchors) != set(files):
        raise ValueError("mismatched anchors")
    if temporal is not None:
        require_complete(files, times, temporal)
    planned = {}
    for u in files:
        ts = times[u]
        slots = make_slots(ts[-1], anchors[u], policy)
        planned[u] = propose(ts, slots, semantic[u], None if temporal is None else temporal[u])
    return planned


def audit_reach(slots, event):
    """Geometry only. Each feasible slot alone can coexist with all original anchors."""
    if (len(event) != 2 or any(type(t) is not int for t in event)
            or min(event) < 0 or width(event) <= 0):
        raise ValueError("invalid event")
    valid = []
    a, b = event
    for i, slot in enumerate(slots):
        w = width(slot.anchor)
        h = (w + b - a + 2) // 3
        if h <= min(w, b - a):
            j = bisect_left(slot.starts, a + h - w)
            if j < len(slot.starts) and slot.starts[j] <= b - h:
                valid.append(i)
    return tuple(valid)


def miss_capacity(slots, events):
    """Upper bound for files with no original matches at tIoU .5.

    Link each event to eligible slot IDs. Match events to distinct slots with
    a four-move cap. Ignoring conflicts between *new* starts only relaxes the
    problem. This does not select starts or combine scores across policies.
    """
    if len(slots) != 8:
        raise ValueError("eight slots required")
    events = tuple(events)
    options = [audit_reach(slots, event) for event in events]
    if any(ratio_at_least(s.anchor, event, 1, 2) for event in events for s in slots):
        raise ValueError("only use on original misses")
    possible = {0}
    for indices in options:
        # One annotation can add at most one slot, regardless of how many fit.
        possible |= {mask | (1 << i) for mask in possible for i in indices
                     if not (mask & (1 << i)) and mask.bit_count() < 4}
    return max(mask.bit_count() for mask in possible)


class Outcome(NamedTuple):
    covered: bool
    first: bool
    five: bool
    order: tuple


def evaluate(files, groups, labels, scores):
    """Same-file tIoU >= .5, stable ranking and same-file suppression above .45.

    groups are previously validated eight-window outputs, ordered by file rank.
    labels maps every known file to its intervals for this query, including
    explicit empty lists for distractors. Never supplied to propose().
    """
    if (len(files) != 4 or len(set(files)) != 4 or set(files) != set(groups)
            or not set(files).issubset(labels) or any(len(g) != 8 for g in groups.values())
            or len(scores) != 32 or not all(isfinite(v) for v in scores)):
        raise ValueError("incomplete or invalid ranking packet")
    pool = [(u, a) for u in files for a in groups[u]]
    for u in files:
        for a in (*groups[u], *labels[u]):
            if (len(a) != 2 or any(type(x) is not int for x in a)
                    or a[0] < 0 or width(a) <= 0):
                raise ValueError("invalid interval")
    hits = [any(ratio_at_least(a, b, 1, 2) for b in labels[u]) for u, a in pool]
    chosen = []
    for i in sorted(range(32), key=lambda i: -scores[i]):
        u, a = pool[i]
        if any(v == u and 145 * overlap(a, b) > 45 * (width(a) + width(b))
               for v, b in (pool[j] for j in chosen)):
            continue
        chosen.append(i)
        if len(chosen) == 5:
            break
    return Outcome(any(hits), hits[chosen[0]], any(hits[i] for i in chosen), tuple(chosen))


def paired(before, after):
    """Compare identical query keys. Keep regressions visible."""
    if not before or set(before) != set(after):
        raise ValueError("identical nonempty query manifests required")
    result = {}
    for key in ("covered", "first", "five"):
        a = {k for k in before if getattr(before[k], key)}
        b = {k for k in after if getattr(after[k], key)}
        result[key] = dict(before=len(a), after=len(b), gained=sorted(b - a), lost=sorted(a - b))
    return result
