"""Fill otherwise padded rows during bounded reranking.

Each site requires one or more independent, physical rows. A width is the
original shape of that source batch, not the number requested. Within a stream,
the reader must group the requested rows by width and pad separately. It must
not deduplicate rows or use their neighbours' outputs as inputs to scoring.

No torch dependency. The core is a request planner, not a GPU allocator.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from typing import Mapping

from request_journal import signature
from review_queue import Report, Task, Wave, _name, _reply
from verified_rerank import Ranking, Rule


@dataclass(frozen=True)
class Charge:
    required: int
    issued: int
    physical: int
    padded: int
    batches: int


@dataclass(frozen=True)
class Planned:
    report: Report
    charges: tuple

    def billed(self, fresh_only=False):
        return Charge(*(sum(getattr(c, key) for c, w in zip(self.charges, self.report.waves)
                            if not fresh_only or not w.reused)
                        for key in Charge.__dataclass_fields__))


def _inputs(tasks, shapes):
    if not isinstance(tasks, Mapping) or not isinstance(shapes, Mapping):
        raise TypeError("expected two mappings")
    if not all(isinstance(t, Task) for t in tasks.values()):
        raise TypeError("expected Task records")
    order = sorted(_name(key) for key in tasks)
    model = {k: Task(_name(tasks[k].stream), dict(tasks[k].visual), tasks[k].rule)
             for k in order}
    states = {k: Ranking(t.visual, t.rule) for k, t in model.items()}
    rows = {}
    for key, widths in shapes.items():
        if (type(key) is not tuple or len(key) != 2 or type(key[1]) is not int
                or key[0] not in model or key[1] not in model[key[0]].visual):
            raise ValueError("unknown source location")
        if (type(widths) is not tuple or not widths or
                any(type(width) is not int or width < 1 for width in widths)):
            raise ValueError("expected nonempty tuple of positive batch widths")
        rows[key] = widths
    if len(rows) != sum(len(task.visual) for task in model.values()):
        raise ValueError("site missing a source layout")
    return model, rows, states


def _fill(mandatory, offers, tasks, rows, size):
    """One mandatory position per active task. Grow only complete prefixes."""
    batch = [(k, offers[k][0]) for k in mandatory]
    base = Counter(w for job in batch for w in rows[job])
    free = {w: -used % w for w, used in base.items()}
    padded = sum(base.values()) + sum(free.values())
    heap = []

    def propose(k, i):
        if i == len(offers[k]):
            return
        t = tasks[k]
        pos = offers[k][i]
        first = float(t.visual[offers[k][0]])
        upper = t.rule.upper(t.visual[pos])
        if upper <= t.rule.threshold:
            return
        if t.rule.mode == "correction" and upper < first - float(t.rule.allowance):
            return
        # A small gap is an opportunity to reverse the ranking, not a prediction.
        gap = t.rule.upper(first) - upper
        heappush(heap, (gap, i, k, pos))

    for k in mandatory:
        propose(k, 1)
    while heap and len(batch) < size:
        _, i, k, pos = heappop(heap)
        need = Counter(rows[k, pos])
        if any(n > free.get(w, 0) for w, n in need.items()):
            continue
        for w, n in need.items():
            free[w] -= n
        batch.append((k, pos))
        propose(k, i+1)
    cost = Charge(len(mandatory), len(batch), padded - sum(free.values()), padded,
                  sum((n+w-1)//w for w, n in base.items()))
    return tuple(batch), cost

def review_padded(tasks, shapes, read, *, size=192, depth=8, per_query=None,
                  journal=None, caller=None, request=None, revision=None, lease=180):
    """Like review_queue.review, with a strict cap on the number of billed sites.

    shapes[(task_id, site)] = (16, 16) means a pair of wrists, each from a
    width-16 batch. (16, 10) means different source sizes. A stream identifies
    all other compatibility constraints. size is the maximum sites per call,
    not a promise about token count, memory use or the width of every batch.
    depth bounds the prefix per task per round; per_query counts speculative
    sites too. A committed call is replayable with the same plan and revision.
    """
    if not callable(read) or any(type(n) is not int or n < 1 for n in (size, depth)):
        raise ValueError("need a reader and positive integer size and depth")
    if per_query is not None and (type(per_query) is not int or per_query < 0):
        raise ValueError("invalid site budget")
    tasks, rows, states = _inputs(tasks, shapes)
    if journal is not None:
        ns = "pad." + signature([_name(caller), _name(request)])
        table = [(k, t.stream, [(i, float(v), rows[k, i]) for i, v in sorted(t.visual.items())],
                  [(f, v if type(v) is str else float(v)) for f, v in sorted(asdict(t.rule).items())])
                 for k, t in tasks.items()]
        plan = signature([1, _name(revision), size, depth, per_query, table])
        if journal.run(ns, "plan", plan, lambda: plan, lease=lease)[0] != plan:
            raise RuntimeError("plan changed")
    elif any(x is not None for x in (caller, request, revision)):
        raise ValueError("replay requires a journal")

    log = []
    charges = []
    while True:
        streams = defaultdict(list)
        offers = {}
        for k, state in states.items():
            left = min(size, depth)
            if per_query is not None:
                left = min(left, per_query-state.check().reads)
            prefix = state.offer(left) if left else ()
            if prefix:
                streams[tasks[k].stream].append(k)
                offers[k] = prefix
        if not offers:
            break
        for stream in sorted(streams):
            waiting = streams[stream]
            for start in range(0, len(waiting), size):
                pairs, charge = _fill(waiting[start:start+size], offers, tasks, rows, size)

                def compute():
                    return _reply(read(stream, pairs), pairs)

                if journal is None:
                    values, reused, attempt = compute(), False, 1
                else:
                    key = signature([plan, stream, pairs])
                    values, reused, attempt = journal.run(
                        ns, str(len(log)), key, compute, lease=lease)
                    if type(values) is not list or len(values) != len(pairs):
                        raise RuntimeError("invalid score receipt")
                    values = _reply(dict(zip(pairs, values)), pairs)
                by_query = defaultdict(list)
                for (k, i), val in zip(pairs, values):
                    by_query[k].append((i, val))
                for k, values_here in by_query.items():
                    states[k].accept(values_here)
                log.append(Wave(stream, pairs, reused, attempt))
                charges.append(charge)
    result = Report({k: v.check() for k, v in states.items()},
                    {k: v.evidence for k, v in states.items()}, tuple(log))
    return Planned(result, tuple(charges))


def demo():
    task = Task("touch", {21: .8, 40: .78, 5: .1}, Rule(.25))
    values = {21: -.25, 40: .25, 5: 0.}
    rows = {("example", k): (4, 4) for k in values}

    def read(stream, pairs):
        return {(k, site): values[site] for k, site in pairs}

    for depth in (1, 2):
        out = review_padded({"example": task}, rows, read, depth=depth)
        print("depth", depth, out.billed(), out.report.decisions["example"])


if __name__ == "__main__":
    demo()
