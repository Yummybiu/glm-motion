"""Cross-query microbatches for exact top-1 verification.

No files or model dependencies unless a request journal is supplied. The reader
receives a stream name and a tuple of (query id, site) jobs. A stream must fix
the prompt, layout family, backend and precision. Real workers can further
partition by source batch size. Never treat padded views as paid decisions.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from typing import Mapping

from request_journal import signature
from verified_rerank import Ranking, Rule


@dataclass(frozen=True)
class Task:
    stream: str
    visual: Mapping[int, float]
    rule: Rule


@dataclass(frozen=True)
class Wave:
    stream: str
    pairs: tuple
    reused: bool
    attempt: int


@dataclass(frozen=True)
class Report:
    decisions: dict
    evidence: dict
    waves: tuple

    @property
    def reads(self):
        return sum(len(w.pairs) for w in self.waves)

    @property
    def fresh(self):
        return sum(len(w.pairs) for w in self.waves if not w.reused)


def _name(k):
    if not isinstance(k, str) or not k:
        raise ValueError("expected a nonempty string")
    return k


def _reply(data, pairs):
    if not isinstance(data, Mapping) or len(data) != len(pairs):
        raise ValueError("one score per job required")
    for key in data:
        if (type(key) is not tuple or len(key) != 2 or not isinstance(key[0], str)
                or type(key[1]) is not int):
            raise ValueError("invalid job identity")
    if set(data) != set(pairs):
        raise ValueError("changed job identities")
    result = []
    for key in pairs:
        x = data[key]
        if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(float(x)):
            raise ValueError("non-finite score")
        result.append(float(x))
    return result


def review(tasks, read, *, size=8, stride=1, per_query=None,
           journal=None, caller=None, request=None, revision=None, lease=180):
    """Issue no more than stride items per task per round, grouped by stream.

    per_query caps unique site evaluations in this plan. A query with budget
    exhausted before a proof is returned as 'review', never a guessed winner.
    A restart replays all committed rounds with the same revision and plan.
    Use a private journal. Failed attempts can consume unrecorded GPU time.
    """
    if not isinstance(tasks, Mapping) or not callable(read):
        raise ValueError("expected queries and a reader")
    for n in (size, stride):
        if type(n) is not int or n <= 0:
            raise ValueError("invalid batching")
    if stride > size:
        raise ValueError("one task prefix must fit in a batch")
    if per_query is not None and (type(per_query) is not int or per_query < 0):
        raise ValueError("invalid budget")
    if any(not isinstance(t, Task) for t in tasks.values()):
        raise TypeError("expected Task records")
    names = sorted(_name(k) for k in tasks)
    groups = {k: _name(tasks[k].stream) for k in names}
    states = {k: Ranking(dict(tasks[k].visual), tasks[k].rule) for k in names}
    if journal is not None:
        ns = "rank." + signature([_name(caller), _name(request)])
        desc = [(k, groups[k], sorted((i, float(v)) for i, v in tasks[k].visual.items()),
                 [(f, x if isinstance(x, str) else float(x))
                  for f, x in sorted(asdict(tasks[k].rule).items())]) for k in names]
        plan = signature([1, _name(revision), desc, size, stride, per_query])
        saved, _, _ = journal.run(ns, "plan", plan, lambda: plan, lease=lease)
        if saved != plan:
            raise RuntimeError("plan receipt mismatch")
    elif any(x is not None for x in (caller, request, revision)):
        raise ValueError("a journal is required for replay")
    log = []
    while True:
        waiting = defaultdict(list)
        for k, state in states.items():
            width = stride if per_query is None else min(stride, per_query - state.check().reads)
            if width > 0:
                keys = state.offer(width)
                if keys:
                    chunks = waiting[groups[k]]
                    if not chunks or len(chunks[-1]) + len(keys) > size:
                        chunks.append([])
                    chunks[-1].extend((k, i) for i in keys)
        if not waiting:
            break
        for group in sorted(waiting):
            for batch in waiting[group]:
                pairs = tuple(batch)

                def compute():
                    return _reply(read(group, pairs), pairs)

                if journal is None:
                    values, reused, attempt = compute(), False, 1
                else:
                    key = signature([plan, group, pairs])
                    values, reused, attempt = journal.run(ns, str(len(log)), key, compute, lease=lease)
                    if (type(values) is not list or len(values) != len(pairs)):
                        raise RuntimeError("invalid batch receipt")
                    values = _reply(dict(zip(pairs, values)), pairs)
                answers = defaultdict(list)
                for (k, i), v in zip(pairs, values):
                    answers[k].append((i, v))
                # All items were issued from these prefixes. Every score is finite.
                for k, rows in answers.items():
                    states[k].accept(rows)
                log.append(Wave(group, pairs, reused, attempt))
    return Report({k: s.check() for k, s in states.items()},
                  {k: s.evidence for k, s in states.items()}, tuple(log))


def example():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from request_journal import Journal
    # Synthetic numbers for two different queries, in the same time window.
    tasks = {
        "phone": Task("held", {22: .8, 34: .74, 51: -.4}, Rule(.25)),
        "watch": Task("touch", {22: .3, 34: .6, 51: -.8}, Rule(.25)),
        "empty": Task("held", {32: -.28, 44: -.5}, Rule(.25)),
        "tie": Task("touch", {12: 1., 21: .75}, Rule(.25)),
    }
    scores = {"phone": {22: -.42, 34: .75}, "watch": {34: .08},
              "tie": {12: 0., 21: 1.}}

    def read(group, pairs):
        return {(k, i): scores[k][i] for k, i in pairs}

    with TemporaryDirectory() as d:
        opts = dict(journal=Journal(Path(d)/"review.db"), caller="demo",
                    request="trial", revision="synthetic1")
        live = review(tasks, read, **opts)
        saved = review(tasks, read, **opts)
        assert saved.fresh == 0 and live.decisions == saved.decisions
        for name, decision in live.decisions.items():
            print(name, decision.status, decision.site, decision.reads, "of", decision.total)
        print("fresh", live.fresh, "replayed", saved.reads - saved.fresh)


if __name__ == "__main__":
    example()
