"""Audit changing visual evidence for exact-set retrieval with two predicates.

Each allowed view can be a tuple of choices for all clips. Supply the same
choices for every query. The oracle uses outcomes and is never a policy.
"""
from dataclasses import dataclass
import numpy as np


# The first attribute might be movement, the second an object in the hands.
QUERIES = ((0, None), (1, None), (None, 0), (None, 1),
           (0, 0), (0, 1), (1, 0), (1, 1))


def select_reader(negative, positive):
    """Pick one fixed prompt on a separate bank, before scoring a query.

    Inputs [example, prompt] are semantic logit(positive) - logit(negative),
    restored after any permutation. Return (prompt index, worst margin).
    Callers must exclude the target group from the bank. A negative worst
    margin means even the selected prompt fails at least one check.
    """
    a, b = (np.asarray(x, dtype=float) for x in (negative, positive))
    if (a.ndim != 2 or b.ndim != 2 or min(a.shape + b.shape) < 1
            or a.shape[1] != b.shape[1] or not np.isfinite(a).all()
            or not np.isfinite(b).all()):
        raise ValueError('Expected two nonempty matrices with the same prompts')
    margins = np.minimum(-a.max(0), b.min(0))
    index = int(margins.argmax())
    return index, float(margins[index])


def retrieve(values):
    """Return a Boolean mask [..., query, clip] for every conjunction.

    The last two axes of values index clips and binary attributes.
    Empty, singleton and multi-clip results are all valid.
    """
    x = np.asarray(values)
    if (x.ndim < 2 or x.shape[-1] != 2 or min(x.shape) < 1
            or x.dtype.kind not in 'iub' or not np.isin(x, [0, 1]).all()):
        raise ValueError('Expected at least one clip with two binary labels')
    a, b = x[..., 0], x[..., 1]
    return np.stack([((a == i) if i is not None else True)
                     & ((b == j) if j is not None else True)
                     for i, j in QUERIES], axis=-2)


def exact_sets(pred, truth):
    """A score tie (-1) on a requested attribute cannot certify the set.

    A tie on an unrequested attribute is harmless. Shape of truth is
    [clip, attribute]. Shape of pred is [..., clip, attribute].
    """
    x = np.asarray(pred)
    y = np.asarray(truth)
    if (y.ndim != 2 or y.shape != x.shape[-2:] or x.dtype.kind not in 'iub'
            or not np.isin(x, [-1, 0, 1]).all()):
        raise ValueError('Prediction and truth must share the same clips')
    equal = (retrieve(np.maximum(x, 0)) == retrieve(y)).all(-1)
    known = (x != -1).all(-2)
    valid = np.stack([known[..., 0] if b is None else
                      known[..., 1] if a is None else known.all(-1)
                      for a, b in QUERIES], axis=-1)
    return equal & valid


def grounded_sets(pred, truth):
    """Score only sets with every explicitly queried predicate correct.

    For instance, "lateral raise with plates" may return an empty set even
    when a lateral raise is mislabelled as a press. Record that as a set
    success but not a success supported by both attribute decisions.
    """
    success = exact_sets(pred, truth)
    correct = (np.asarray(pred) == np.asarray(truth)).all(-2)
    return success & np.stack([correct[..., 0] if b is None else
                               correct[..., 1] if a is None else correct.all(-1)
                               for a, b in QUERIES], axis=-1)


@dataclass(frozen=True)
class Ceiling:
    questions: int
    shared: int
    conditional: int
    shared_choices: tuple
    missed_by_all: tuple
    conflicts: tuple


def ceiling(success):
    """Compare the best shared view with a separate oracle per question.

    Input [choice, query, replay] holds exact-set successes. A success
    needs the SAME choice to pass all requested replays. Conflicts only
    count pairs of solvable questions with disjoint successful choices.
    A positive gap can also occur without any pairwise conflict.
    """
    s = np.asarray(success)
    if s.ndim != 3 or min(s.shape) < 1 or s.dtype.kind != 'b':
        raise ValueError('Expected a nonempty Boolean choice/query/replay cube')
    ok = s.all(2)
    counts = ok.sum(1)
    possible = ok.any(0)
    idx = np.flatnonzero(possible)
    conflicts = tuple((int(i), int(j)) for i in idx for j in idx
                      if i < j and not (ok[:, i] & ok[:, j]).any())
    best = int(counts.max())
    return Ceiling(s.shape[1], best, int(possible.sum()),
                   tuple(np.flatnonzero(counts == best).tolist()),
                   tuple(np.flatnonzero(~possible).tolist()), conflicts)
