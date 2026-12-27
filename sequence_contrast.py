"""Inspect frozen three-way choices on matched increase/decrease questions.

Each input row is (three integer measurements, logits_for_increase,
logits_for_decrease). Both logit matrices use the three cyclic option orders
accepted by sequence_metrics.unrotate. A row represents the same visual evidence
and stage for both directions. Time localization is scored separately.
"""

from fractions import Fraction

from sequence_metrics import first_match, unrotate


def no_match_margin(rotations):
    """Return the actual answer and the margin of 'no match' over either pair."""
    if len(rotations) != 3:
        raise ValueError("Expected three rotations and the third option for no match")
    answer, _ = unrotate(rotations)
    # Subtract before dividing. Two mathematically equal margins can otherwise
    # differ by one rounding unit when their absolute logit levels differ.
    totals = [sum(Fraction(row[(slot - shift) % 3]) for shift, row in enumerate(rotations))
              for slot in range(3)]
    return answer, float((totals[2] - max(totals[:2])) / 3)


def direction_audit(rows, gap=80):
    """Question pairs with exactly one no-match support the margin comparison.

    No threshold is selected. A positive margin means the third option wins
    outright. Its relative order across two questions can still be informative
    when both margins are negative.
    """
    stats = dict(questions=0, negatives=0, false_positives=0, selected_none=0,
                 answer_changes=0, both_correct=0, comparable=0,
                 wins=0, losses=0, ties=0)
    directions = {s: [0, 0] for s in (1, -1)}
    for values, up, down in rows:
        if len(values) != 3 or not all(type(v) is int for v in values):
            raise ValueError("Need three quantized integer reference measurements")
        truth = [first_match(values, s, gap) for s in (1, -1)]
        decisions, margins = zip(no_match_margin(up), no_match_margin(down))
        stats['questions'] += 2
        stats['negatives'] += truth.count(2)
        stats['selected_none'] += decisions.count(2)
        stats['false_positives'] += sum(a == 2 and b != 2 for a, b in zip(truth, decisions))
        stats['answer_changes'] += int(decisions[0] != decisions[1])
        stats['both_correct'] += int(tuple(truth) == decisions)
        if truth.count(2) != 1:
            continue
        stats['comparable'] += 1
        index = truth.index(2)
        delta = margins[index] - margins[1 - index]
        sign = (1, -1)[index]
        directions[sign][0] += 1
        directions[sign][1] += 2 if delta > 0 else 1 if delta == 0 else 0
        stats['wins' if delta > 0 else 'losses' if delta < 0 else 'ties'] += 1
    for sign, name in [(1, 'up'), (-1, 'down')]:
        n, twice_wins = directions[sign]
        stats[name + '_no_match'] = n
        stats[name + '_rate'] = twice_wins / (2 * n) if n else None
    stats['balanced'] = (
        (stats['up_rate'] + stats['down_rate']) / 2
        if stats['up_no_match'] and stats['down_no_match'] else None
    )
    return stats
