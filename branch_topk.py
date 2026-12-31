"""Shortlist by tree, deliver only serially reread timestamps, include cutoff ties.

A radius is an assumption about each raw signed option margin. Unvisited clips
can violate it. Use --exhaustive when a guaranteed reference ranking is required.
"""
import argparse
import heapq
import json
import math
from dataclasses import dataclass

from ask_instant import locate, result
from branch_prompts import Batch, requests
from guarded_branches import inspect, tolerance
from six_views import SITES


@dataclass(frozen=True)
class Ranking:
    keys: tuple
    checked: tuple
    exceeded: tuple
    bound: float | None
    cutoff: float | None
    largest_error: float

    @property
    def complete_scan(self):
        return self.bound is None


def _positive(k):
    if type(k) is not int or k <= 0:
        raise ValueError('expected a positive integer')
    return k


def _error(a, b):
    # Both orders have already been validated by inspect.
    return max(abs((x[0]-x[1])-(y[0]-y[1])) for u, v in zip(a, b)
               for x, y in zip(u, v))


def shortlist(proposals, read, *, top=5, radius, fallback=True):
    """One question. read(key) must return both serial orders on the SAME six frames.

    Only reread scores compete. Equal positive scores across clips are kept,
    whereas a within-clip tie cannot nominate a unique frame.
    """
    eps = tolerance(radius)
    _positive(top)
    if not proposals or not callable(read) or type(fallback) is not bool:
        raise ValueError('expected a nonempty library and a serial reader')
    queue = []
    for key, pairs in proposals.items():
        if not isinstance(key, str) or not key:
            raise ValueError('need distinct nonempty string keys')
        upper = inspect(pairs, eps).maximum + eps
        if not math.isfinite(upper):
            raise ValueError('invalid bound')
        queue.append((-upper, key))
    queue.sort()
    checked, exceeded, accepted, heap = [], [], [], []
    largest = 0.
    remaining = None
    for neg, key in queue:
        if not (exceeded and fallback):
            if neg >= 0 or (len(heap) == top and -neg < heap[0]):
                remaining = -neg
                break
        exact = read(key)
        verdict = inspect(exact, 0)
        gap = _error(proposals[key], exact)
        if not math.isfinite(gap):
            raise ValueError('invalid score deviation')
        largest = max(largest, gap)
        if gap > eps:
            exceeded.append(key)
        checked.append(key)
        if verdict.winner is None or verdict.maximum <= 0:
            continue
        accepted.append((-verdict.maximum, key))
        if len(heap) == top:
            heapq.heappushpop(heap, verdict.maximum)
        else:
            heapq.heappush(heap, verdict.maximum)
    cutoff = heap[0] if len(heap) == top else None
    winners = tuple(k for s,k in sorted(accepted) if cutoff is None or -s >= cutoff)
    return Ranking(winners, tuple(checked), tuple(exceeded), remaining, cutoff, largest)


def search(db, runner, clauses, *, top=5, radius=None, rows, exhaustive=False):
    """Read-only search. No partial results or writes to the reference answer cache."""
    if isinstance(clauses, (str, bytes)):
        raise ValueError('expected a list of questions')
    clauses = tuple(clauses)
    jobs = requests(clauses)
    sheets = db.clips()
    if not sheets or db.revision != runner.revision:
        raise ValueError('empty index or mismatched revision')
    if type(exhaustive) is not bool or exhaustive != (radius is None):
        raise ValueError('supply a radius or specify exhaustive')
    if not exhaustive:
        radius = tolerance(radius)
    _positive(top)
    ceiling = len(sheets)*SITES*len(jobs)*(1 if exhaustive else 2)
    if _positive(rows) < ceiling:
        raise ValueError('insufficient worst-case budget')
    proposal = None if exhaustive else Batch(runner, clauses, 'tree')
    rough = {} if exhaustive else {k:proposal.read(db.block(k)) for k in sheets}
    answers = []
    positions = len(sheets)*proposal.cost['inputs'] if proposal else 0
    total = 0
    for j, text in enumerate(clauses):
        batch = Batch(runner, [text], 'serial')
        evidence = {}

        def read(key):
            pairs = batch.read(db.block(key))[0]
            evidence[key] = result(batch.identity, sheets[key], text, pairs)
            return pairs

        if exhaustive:
            for key in sheets:
                read(key)
            live = sorted((-max(r['scores']), k) for k,r in evidence.items()
                          if max(r['scores']) > 0 and r['scores'].count(max(r['scores'])) == 1)
            cutoff = -live[top-1][0] if len(live) >= top else None
            keys = tuple(k for s,k in live if cutoff is None or -s >= cutoff)
            audit = Ranking(keys, tuple(evidence), (), None, cutoff, 0.)
        else:
            audit = shortlist({k:v[j] for k,v in rough.items()}, read, top=top, radius=radius)
        ranked = []
        for k in audit.keys:
            r = evidence[k]
            item = locate(sheets[k], text, r)
            if item['decision'] != 'review':
                raise ValueError('unconfirmed result')
            item['score'] = max(r['scores'])
            ranked.append(item)
        positions += len(evidence)*batch.cost['inputs']
        total += len(evidence)
        answers.append(dict(query=text, ranked=ranked, cutoff=audit.cutoff, checked=len(evidence),
                            boundary_tie=len(ranked)>top, max_unread=audit.bound,
                            exhaustive=audit.complete_scan, serial_engine=batch.identity,
                            exceeded=len(audit.exceeded),
                            max_observed_error=None if exhaustive or not evidence else audit.largest_error))
    return dict(revision=db.revision, tree=proposal.identity if proposal else None, clips=len(sheets),
                approximate=any(not a['exhaustive'] for a in answers), radius=radius, top=top,
                logical_rows=total*2*SITES+(0 if exhaustive else len(sheets)*SITES*len(jobs)),
                positions=positions, answers=answers)


def main(argv=None):
    from instant_store import Store
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('db')
    p.add_argument('--model', required=True)
    p.add_argument('-q', action='append', required=True)
    p.add_argument('--top', type=int, default=5)
    p.add_argument('--rows', required=True, type=int)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--radius', type=float)
    group.add_argument('--exhaustive', action='store_true')
    a = p.parse_args(argv)
    n = len(requests(a.q))*SITES
    if not a.exhaustive:
        tolerance(a.radius)
    with Store(a.db, readonly=True) as db:
        count = len(db.clips())
        if a.top <= 0 or not count or a.rows < n*count*(1 if a.exhaustive else 2):
            p.error('bad top, empty library or insufficient rows, no model loaded')
        from bank_query import local_reader
        from instant_search import Runner
        out = search(db, Runner(local_reader(a.model)), a.q, top=a.top,
                     rows=a.rows, radius=a.radius, exhaustive=a.exhaustive)
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
