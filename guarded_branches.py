"""Guard a fast two-polarity score against close rivals or an uncertain sign.

A tolerance is an operating assumption, not an analytical bound for BF16. This
module does not certify a checkpoint or override the original response cache.
"""
import math
from dataclasses import dataclass

from ask_instant import result, locate
from branch_prompts import Batch, requests
from episode_video import digest
from request_journal import signature
from six_views import SITES


def tolerance(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError('supply a nonnegative finite tolerance')
    return float(value)


@dataclass(frozen=True)
class Guard:
    # A shared maximum is not a unique winner even when both entries are negative.
    winner: int | None
    gap: float
    maximum: float
    reasons: tuple[str, ...]

    @property
    def repeat(self):
        return bool(self.reasons)


def inspect(pairs, radius):
    """Use a per-margin radius. Re-evaluate *all six* observations on uncertainty.

    Stable means the unique maximum is separated under every permitted error
    and its positive/nonpositive status cannot change. We deliberately repeat
    on the exact boundary, including a nonpositive maximum.
    """
    eps = tolerance(radius)
    if len(pairs) != 2 or any(len(a) != SITES for a in pairs):
        raise ValueError('expected two full readings')
    values = []
    for a, b in zip(*pairs):
        if any(len(r) != 3 or type(r[2]) is not int or r[2] < 0 or
               any(type(x) not in (int, float) or not math.isfinite(x) for x in r[:2])
               for r in (a, b)):
            raise ValueError('bad row')
        margins = a[0] - a[1], b[1] - b[0]
        if not all(math.isfinite(x) for x in margins):
            raise ValueError('non-finite difference')
        values.append(min(margins))
    first, second = sorted(values, reverse=True)[:2]
    gap = first - second
    if not math.isfinite(gap):
        raise ValueError('invalid lead')
    reasons = []
    if not gap:
        reasons.append('tie')
    elif gap <= 2 * eps:
        reasons.append('rival')
    if abs(first) <= eps:
        reasons.append('threshold')
    return Guard(values.index(first) if gap else None, gap, first, tuple(reasons))


def replay(first, repeat, radius):
    """Pure policy. The callback is invoked once for every disputed question."""
    eps = tolerance(radius)
    if not first:
        raise ValueError('no readings')
    warnings = [inspect(v, eps) for v in first]
    picked = []
    for j, flag in enumerate(warnings):
        item = first[j]
        if flag.repeat:
            item = repeat(j)
            inspect(item, 0)
        picked.append(item)
    return picked, warnings


class Review:
    """Use a tree proposal and question-specific, fixed-shape serial reruns.

    Does not make the intermediate scores bitwise identical to serial.
    No disk answer cache. The output identifies the path for each question.
    """

    def __init__(self, runner, clauses, radius):
        self.radius = tolerance(radius)
        if isinstance(clauses, (str, bytes)):
            raise ValueError('provide an iterable of descriptions')
        self.clauses = tuple(clauses)
        self.tree = Batch(runner, self.clauses, 'tree')
        self.serial = [Batch(runner, [q], 'serial') for q in self.clauses]
        self.revision = runner.revision
        self.identity = signature(['tree-review-v1', digest(__file__), self.tree.identity,
                                   [b.identity for b in self.serial], self.radius])

    def read(self, block):
        initial = self.tree.read(block)
        return replay(initial, lambda j: self.serial[j].read(block)[0], self.radius)

    def ask(self, db):
        if db.revision != self.revision:
            raise ValueError('index version mismatch')
        items = db.clips()
        if not items:
            raise ValueError('no clips')
        answers = []
        rows = reruns = 0
        for key, sheet in items.items():
            values, flags = self.read(db.block(key))
            rows += self.tree.cost['inputs']
            for j, (q, pairs, test) in enumerate(zip(self.clauses, values, flags, strict=True)):
                if test.repeat:
                    rows += self.serial[j].cost['inputs']
                    reruns += 1
                rec = result(self.identity, sheet, q, pairs)
                answer = locate(sheet, q, rec)
                answer.update(reader='serial' if test.repeat else 'tree',
                              initial_gap=test.gap, initial_max=test.maximum, reasons=test.reasons)
                answers.append(answer)
        return dict(backend='tree-review', revision=self.identity, clips=len(items), radius=self.radius,
                    approximate=True, serial_rechecks=reruns, positions=rows, answers=answers,
                    logical_rows=(len(answers)+reruns)*2*SITES)


def main(argv=None):
    import argparse
    import json
    from instant_store import Store
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('db')
    p.add_argument('--model', required=True)
    p.add_argument('-q', action='append', required=True)
    p.add_argument('--radius', type=float, required=True)
    p.add_argument('--rows', type=int, required=True, help='ceiling including possible rechecks')
    a = p.parse_args(argv)
    jobs = requests(a.q)
    eps = tolerance(a.radius)
    with Store(a.db, readonly=True) as db:
        n = len(db.clips())
        if not n or 2*n*len(jobs)*SITES > a.rows:
            p.error('empty index or insufficient worst-case budget, no model loaded')
        from bank_query import local_reader
        from instant_search import Runner
        engine = Runner(local_reader(a.model))
        if engine.revision != db.revision:
            p.error('index revision differs')
        out = Review(engine, a.q, eps).ask(db)
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
