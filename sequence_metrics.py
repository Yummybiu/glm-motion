"""Scoring for three repeated actions. All values are quantized before comparison."""
from math import isfinite


def unrotate(logits):
    """The options are shifted left by one more place on each successive row."""
    n = len(logits)
    if n < 2 or any(len(row) != n or not all(map(isfinite, row)) for row in logits):
        raise ValueError("Need one finite logit vector per circular permutation")
    scores = [sum(row[(option - turn) % n] for turn, row in enumerate(logits)) / n
              for option in range(n)]
    return scores.index(max(scores)), scores


def first_match(values, direction, gap=80):
    """Return 0/1 for the first qualifying pair, 2 if no pair qualifies."""
    if direction not in (1, -1) or len(values) != 3 or gap <= 0:
        raise ValueError("Expected three measurements, a direction and positive gap")
    return next((i for i in (0, 1) if direction * (values[i + 1] - values[i]) >= gap), 2)


def assess(center, sampled, inside, direction, prediction, gap=80):
    """Score against independent reference states, not the input measurements.

    A local hit must support the requested change at both instants. A negative
    requires inspection of all three instants. The strict metric also checks
    whether another qualifying match would have appeared earlier.
    """
    if len(inside) != 3 or len(sampled) != 3:
        raise ValueError("Three observations required")
    ok = [hit and x is not None for x, hit in zip(sampled, inside)]
    gold = first_match(center, direction, gap)
    correct = gold == prediction
    selected = [0, 1, 2] if gold == 2 else [gold, gold + 1]
    localized = all(ok[i] for i in selected)
    strict = all(ok) and first_match(sampled, direction, gap) == gold
    supported = strict if gold == 2 else (
        localized and direction * (sampled[gold + 1] - sampled[gold]) >= gap)
    return dict(gold=gold, answer=int(correct), localized=int(localized),
                supported=int(supported), joint=int(correct and supported),
                strict=int(correct and strict), negative=int(gold == 2),
                false_positive=int(gold == 2 and prediction in (0, 1)),
                missed=int(gold != 2 and prediction not in (0, 1)))


def paired(left, right):
    """Count discordant binary outcomes on common keys only."""
    common = left.keys() & right.keys()
    return dict(n=len(common), left_only=len(left) - len(common),
                right_only=len(right) - len(common),
                wins=sum(int(left[k] and not right[k]) for k in common),
                losses=sum(int(right[k] and not left[k]) for k in common))
