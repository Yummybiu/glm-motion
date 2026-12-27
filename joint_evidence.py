"""Is there room for a question-dependent joint selector on a fixed replay budget?

The model chooses a relation. Each relation nominates a slot from the same
three times. No answers or future frames are passed to the selector.
"""
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import median
from typing import Tuple

from phase_score import nearest


def _three(values):
    values = tuple(values)
    if len(values) != 3 or not all(isfinite(v) for v in values):
        raise ValueError("Expected three finite values")
    return values


def _slots(values):
    values = _three(values)
    if any(type(v) is not int or not 0 <= v <= 2 for v in values):
        raise ValueError("Slot indices must be 0, 1 or 2")
    return values


def _index(v):
    if type(v) is not int or not 0 <= v <= 2:
        raise ValueError("Invalid choice")
    return v


def shared_times(history, last_preview=9):
    """History rows are past descending, lowest and rising times."""
    history = [_three(row) for row in history]
    if not history or any(not 0 <= a < b < c for a, b, c in history):
        raise ValueError("Need past phases in chronological order")
    if type(last_preview) is not int or last_preview < 0:
        raise ValueError("Nonnegative last preview required")
    slots = []
    for col in zip(*history):
        last = slots[-1] if slots else last_preview
        slots.append(max(last + 1, round(median(col))))
    return tuple(slots)


def nominations(candidates, predicted_times):
    """Take lower-body, arm and coordination timing estimates to slot IDs."""
    times = _three(candidates)
    return tuple(nearest(times, t) for t in _three(predicted_times))


def centered_times(history, step=4, last_preview=9):
    """Place three slots around the past median for a single event."""
    values = tuple(history)
    if not values or any(not isfinite(t) or t < 0 for t in values):
        raise ValueError("Expected past event times")
    if type(last_preview) is not int or last_preview < 0 or type(step) is not int or step < 1:
        raise ValueError("Invalid preview or spacing")
    center = max(last_preview + 1 + step, round(median(values)))
    return center - step, center, center + step


def motion_features(points, torso):
    """Four rows of y midpoints: shoulders, elbows, wrists, hips, knees, ankles.

    torso is the mean Euclidean shoulder-to-hip length of the first two
    frames. Larger y means lower on screen. No temporal interpolation.
    """
    rows = tuple(tuple(p) for p in points)
    if len(rows) != 4 or any(len(p) != 6 or not all(map(isfinite, p)) for p in rows):
        raise ValueError("Four previews and six midpoints required")
    if not isfinite(torso) or torso <= 0:
        raise ValueError("Invalid scale")
    deltas = []
    for s, e, u, h, k, a in rows:
        deltas.append(tuple(v / torso for v in (h-a, s-u, k-a, s-e, h-k, e-u)))
    origin = tuple((a + b) / 2 for a, b in zip(*deltas[:2]))
    rates = [tuple(a - b for a, b in zip(x, origin)) for x in deltas]

    def flatten(frames, mult=1.0):
        return tuple(mult * v / sqrt(3) for row in frames for v in row)

    def change(frames):
        return flatten([tuple(b - a for a, b in zip(x, y))
                        for x, y in zip(frames, frames[1:])], .6)

    def limb(cols):
        levels = [tuple(x[j] for j in cols) for x in deltas]
        speeds = [tuple(x[j] for j in cols) for x in rates]
        return flatten(levels, .45) + flatten(speeds) + change(levels)

    leg = limb((0, 4, 2))
    arm = limb((1, 3, 5))
    offsets = [(r[0]-r[1], r[4]-r[3], r[0]-r[3]) for r in rates]
    coordination = flatten(offsets) + change(offsets)
    return dict(lower=leg, upper=arm, sync=coordination,
                multi=leg + arm + tuple(.65 * v for v in coordination))


def retrieve(current, history, event_times, neighbors=1):
    """Predict event times via Euclidean distance and stable tie breaking."""
    history, targets = tuple(history), tuple(event_times)
    if (len(history) != len(targets) or type(neighbors) is not int or
            not 1 <= neighbors <= len(history)):
        raise ValueError("Provide a time per history item and a valid neighbor count")
    if not all(isfinite(v) and v >= 0 for v in targets):
        raise ValueError("Invalid event time")
    estimates = {}
    for key in ('lower', 'upper', 'sync', 'multi'):
        query = tuple(current[key])
        vectors = [tuple(x[key]) for x in history]
        if (not query or not all(map(isfinite, query)) or
                any(len(v) != len(query) or not all(map(isfinite, v)) for v in vectors)):
            raise ValueError("Mismatched motion features")
        distances = [sum((a-b)**2 for a, b in zip(query, v)) for v in vectors]
        indices = sorted(range(len(history)), key=distances.__getitem__)[:neighbors]
        estimates[key] = median(targets[i] for i in indices)
    return estimates


def need_distinct_slots(first, second):
    """Separate uncovered pairs from pairs that need two different choices."""
    a, b = _three(first), _three(second)
    if any(v not in (0, 1) for v in a + b):
        raise ValueError("Expected binary outcomes")
    if not any(a) or not any(b):
        return None
    return not any(x and y for x, y in zip(a, b))


def relation_ceiling(repetitions):
    """Offline comparison of four ways to choose a relation.

    Each 3x3 matrix gives binary outcomes of selecting each relation
    (columns) for each question (rows), on the same repetition. All
    choices use hindsight. None is an inference-time policy.
    """
    observations = []
    for matrix in repetitions:
        rows = tuple(_three(row) for row in matrix)
        if len(rows) != 3 or any(x not in (0, 1) for row in rows for x in row):
            raise ValueError("Each repetition needs three binary rows")
        observations.append(rows)
    if not observations:
        raise ValueError("At least one repetition required")

    def shared(matrix):
        return max(map(sum, zip(*matrix)))

    def free(matrix):
        return sum(map(max, matrix))

    pooled = [tuple(map(sum, zip(*same_question)))
              for same_question in zip(*observations)]
    return dict(
        questions=3 * len(observations),
        single=shared(pooled),
        per_question=free(pooled),
        per_repetition=sum(map(shared, observations)),
        per_query=sum(map(free, observations)),
        need_switch=sum(shared(m) < free(m) for m in observations),
        all_three=sum(free(m) == 3 for m in observations),
        need_for_all_three=sum(shared(m) < free(m) == 3 for m in observations),
        decisive=sum(min(r) != max(r) for m in observations for r in m),
    )


@dataclass(frozen=True)
class Decision:
    slots: Tuple[int, int, int]
    relation: int

    def __post_init__(self):
        object.__setattr__(self, "slots", _slots(self.slots))
        _index(self.relation)

    @property
    def selected(self):
        return self.slots[self.relation]

    def substitute(self, other):
        """Substitute only the relation. Keep the original nominations."""
        return Decision(self.slots, other)


def audit(decision, baseline, joint):
    """Offline only. joint contains time, state and answer success per slot."""
    outcome = _three(joint)
    if any(v not in (0, 1) for v in outcome):
        raise ValueError("Binary outcomes required")
    accessible = [outcome[i] for i in decision.slots]
    picked = outcome[decision.selected]
    base = outcome[_index(baseline)]
    return dict(
        disagree=int(len(set(decision.slots)) > 1),
        decisive=int(min(accessible) != max(accessible)),
        reachable=max(accessible),
        candidate_ceiling=max(outcome),
        success=picked,
        missed=int(max(accessible) > picked),
        win=int(picked > base),
        loss=int(picked < base),
    )


def compare_prefixes(hip_a, hip_b, arm_a, arm_b,
                     hip_tolerance=0.05, arm_change=0.10):
    """All measurements use the same duration and torso length units."""
    values = hip_a, hip_b, arm_a, arm_b, hip_tolerance, arm_change
    if not all(isfinite(v) for v in values) or hip_tolerance < 0 or arm_change <= 0:
        raise ValueError("Invalid motion measurement")
    return (abs(hip_a - hip_b) <= hip_tolerance,
            abs(arm_a - arm_b) >= arm_change)
