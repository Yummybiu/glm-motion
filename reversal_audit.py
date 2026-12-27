"""Paired evaluation for the earliest qualifying change in three repetitions."""
from sequence_metrics import assess


def _source(clips, position):
    return frozenset() if position == 2 else frozenset(clips[position:position + 2])


def audit_reversal(clips, center, observed, inside, direction, answers, *, flip_direction, gap=80):
    """Compare a forward query and one with repetitions shown in reverse.

    Answers are positions in each presentation (0, 1, or 2 for absent).
    Set flip_direction=True to reverse both the observations and the question.
    The logged responses must already correspond to these two presentations.
    Use independent references at phase centers and at the selected frames.
    """
    ids, states, samples, hits, picks = map(tuple, (clips, center, observed, inside, answers))
    if len(ids) != 3 or None in ids or len(set(ids)) != 3:
        raise ValueError("Provide three distinct source IDs")
    if len(picks) != 2 or any(type(i) is not int or i not in (0, 1, 2) for i in picks):
        raise ValueError("Need two positions, 0, 1 or 2")
    if any(len(v) != 3 for v in (states, samples, hits)):
        raise ValueError("Need three observations per field")
    if any(type(i) is not int for i in states) or any(
            i is not None and type(i) is not int for i in samples):
        raise ValueError("Expected integer references and optional missing samples")
    if type(flip_direction) is not bool or any(type(i) is not bool for i in hits):
        raise ValueError("Direction switch and window flags must be bools")
    if type(direction) is not int or direction not in (-1, 1) or type(gap) is not int or gap <= 0:
        raise ValueError("Expected a sign and a positive integer gap")

    second = -direction if flip_direction else direction
    left = assess(states, samples, hits, direction, picks[0], gap)
    right = assess(states[::-1], samples[::-1], hits[::-1], second, picks[1], gap)
    gold = (left["gold"], right["gold"])
    if flip_direction:
        count = sum(direction * (b - a) >= gap for a, b in zip(states, states[1:]))
        subset = ("none", "one", "two")[count]
    elif (gold[0] == 2) != (gold[1] == 2):
        subset = "existence"
    else:
        subset = "both_negative" if gold[0] == 2 else "both_positive"
    required = _source(ids, gold[0]) != _source(ids[::-1], gold[1])
    predicted = _source(ids, picks[0]) != _source(ids[::-1], picks[1])
    return dict(subset=subset, gold=gold, answer=left["answer"] * right["answer"],
                support=left["supported"] * right["supported"],
                joint=left["joint"] * right["joint"],
                strict=left["strict"] * right["strict"],
                position_change=int(gold[0] != gold[1]), position_switched=int(picks[0] != picks[1]),
                source_change=int(required), source_switched=int(predicted))
