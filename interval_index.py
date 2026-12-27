"""Composition and paired evaluation for pre-segmented action retrieval.

A query specifies the action immediately after a change in a list of three
clips. Clip IDs stay tied to source intervals when the list is permuted.
All inputs are in-memory, with no dataset or framework dependencies.
"""
from collections import Counter
from itertools import permutations
from math import isfinite


def _list(clips):
    ids = tuple(clips)
    if len(ids) != 3 or len(set(ids)) != 3:
        raise ValueError("Three distinct source clip IDs required")
    return ids


def locate(clips, labels, target):
    """Return a pair of source IDs, or () for no match. Missing labels raise."""
    ids = _list(clips)
    values = tuple(labels[k] for k in ids)
    if target is None or any(x is None for x in values):
        raise ValueError("Missing information cannot certify a negative")
    for j in range(2):
        if values[j] != target and values[j + 1] == target:
            return ids[j:j + 2]
    return ()


def score_list(clips, reference, predicted, targets):
    """Evaluate one fixed list with its full set of distinct query targets."""
    ids = _list(clips)
    targets = tuple(targets)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Provide a nonempty set of distinct queries")
    result = Counter(n=len(targets), positive=0, hit=0, fp=0, miss=0, wrong_pair=0)
    for t in targets:
        gold = locate(ids, reference, t)
        got = locate(ids, predicted, t)
        result['positive'] += int(bool(gold))
        if gold and got == gold:
            result['hit'] += 1
        elif got and not gold:
            result['fp'] += 1
        elif gold and not got:
            result['miss'] += 1
        elif got != gold:
            result['wrong_pair'] += 1
    result['negative'] = result['n'] - result['positive']
    result['correct'] = result['negative'] - result['fp'] + result['hit']
    result['exact'] = int(result['n'] == result['correct'])
    return dict(result)


def reorder_effect(clips, reference, predicted, target):
    """Contrast orders 1-2-3 and 3-1-2 using source IDs, not answer slots."""
    ids = _list(clips)
    orders = (ids, (ids[2], ids[0], ids[1]))
    truth = [locate(order, reference, target) for order in orders]
    answers = [locate(order, predicted, target) for order in orders]
    if not truth[0]:
        kind = 'gain' if truth[1] else 'absent'
    elif not truth[1]:
        kind = 'lose'
    else:
        kind = 'same_pair' if truth[0] == truth[1] else 'new_pair'
    return dict(kind=kind, changed=int(answers[0] != answers[1]),
                both=int(answers == truth))


def unordered_distance(a, b):
    """Sum of squared distances under the best of six frame correspondences."""
    left = tuple(tuple(x) for x in a)
    right = tuple(tuple(x) for x in b)
    if len(left) != 3 or len(right) != 3:
        raise ValueError("Expected two sets of three frames")
    width = len(left[0])
    if not width or any(len(x) != width or not all(map(isfinite, x)) for x in left + right):
        raise ValueError("Inconsistent or invalid frame descriptors")
    return min(sum((float(x) - float(y)) ** 2
                   for u, v in zip(left, order) for x, y in zip(u, v))
               for order in permutations(right))


def paired_counts(left, right):
    """Pairs are keyed by source, list position, query and order as applicable."""
    if not left or left.keys() != right.keys():
        raise ValueError("Expected identical, nonempty key sets")
    if any(x not in (0, 1) for x in (*left.values(), *right.values())):
        raise ValueError("Expected binary outcomes")
    cells = Counter((int(left[k]), int(right[k])) for k in left)
    return dict(n=len(left), wins=cells[1, 0], losses=cells[0, 1],
                both=cells[1, 1], neither=cells[0, 0])
