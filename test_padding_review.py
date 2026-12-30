import random
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from padding_review import Charge, review_padded
from request_journal import Conflict, Journal
from review_queue import Task, review
from verified_rerank import Rule


def score(q):
    return lambda stream, jobs: {pair: q[pair] for pair in reversed(jobs)}


def exhaustive(t, q):
    if not t.visual:
        return "empty", None, None
    scores = {i: t.rule.score(v, q[i]) for i, v in t.visual.items()}
    high = max(scores.values())
    if high <= t.rule.threshold:
        return "below", None, None
    wins = [i for i in scores if scores[i] == high]
    if len(wins) != 1:
        return "tie", None, high
    return "selected", wins[0], high


class Tests(unittest.TestCase):
    def setUp(self):
        self.j = {"a": Task("one", {1: .75, 3: .625, 2: .25}, Rule(.25))}
        self.rows = {("a", i): (4, 4) for i in (1, 2, 3)}
        self.query = {("a", 1): -.25, ("a", 3): .25, ("a", 2): .25}

    def test_prefix_proof(self):
        fn = score(self.query)
        lazy = review_padded(self.j, self.rows, fn, depth=1)
        out = review_padded(self.j, self.rows, fn)
        self.assertEqual(out.billed(), Charge(1, 2, 4, 4, 1))
        self.assertEqual(lazy.billed(), Charge(2, 2, 4, 8, 2))
        self.assertEqual(out.report.decisions, lazy.report.decisions)
        self.assertEqual(out.report.decisions["a"].site, 3)
        # Already decided sites are not re-opened on another wave.
        self.assertEqual(out.report.evidence["a"], ((1, -.25), (3, .25)))

    def test_below_empty_and_budget(self):
        tasks = {**self.j, "b": Task("one", {}, Rule(0)),
                 "d": Task("one", {1: -.5}, Rule(.25))}
        rows = {**self.rows, ("d", 1): (3,)}
        x = review_padded(tasks, rows, self.fail, per_query=0)
        self.assertEqual(x.billed(), Charge(0, 0, 0, 0, 0))
        self.assertEqual([x.report.decisions[k].status for k in "abd"], ["review", "empty", "below"])
        y = review_padded(tasks, rows, score(self.query), per_query=1)
        self.assertFalse(y.report.decisions["a"].exact)
        self.assertEqual(y.billed().issued, 1)
        self.assertEqual(y.report.decisions["a"].max_unread, .875)

    def test_charge_overread(self):
        self.query["a", 1] = .25
        x = review_padded(self.j, self.rows, score(self.query))
        self.assertEqual(x.report.decisions["a"].site, 1)
        self.assertEqual(x.report.reads, 2)
        self.assertEqual(x.billed().required, 1)

    def test_shapes_are_not_interchangeable(self):
        rows = {**self.rows, ("a", 3): (4, 8)}
        x = review_padded(self.j, rows, score(self.query))
        self.assertEqual(len(x.charges), 2)
        self.assertEqual(x.charges[0], Charge(1, 1, 2, 4, 1))
        # The second wave now has room in widths 4 and 8. Charge the extra pair.
        self.assertEqual(x.charges[1], Charge(1, 2, 4, 12, 2))
        self.assertEqual(x.billed(), Charge(2, 3, 6, 16, 3))
        y = review_padded(self.j, {**rows, ("a", 2): (5, 5)}, score(self.query))
        self.assertEqual(y.billed(), Charge(2, 2, 4, 16, 3))

    def test_ties_at_bound(self):
        self.query["a", 3] = -.25
        x = review_padded(self.j, self.rows, score(self.query))
        self.assertEqual(x.report.decisions["a"].status, "tie")
        self.assertEqual(x.billed(), Charge(2, 3, 6, 8, 2))

    def test_bad_plans_or_outputs(self):
        for rows in ({}, {("a", 1): ()}, {**self.rows, ("a", 3): (True,)},
                     {**self.rows, ("a", 2): (0,)}, {**self.rows, ("a", 5): (4,)}):
            with self.assertRaises(ValueError):
                review_padded(self.j, rows, self.fail)
        for opt in (dict(depth=True), dict(size=-1), dict(per_query=.1), dict(request="key")):
            with self.assertRaises(ValueError):
                review_padded(self.j, self.rows, self.fail, **opt)
        for data in ({}, {("a", 1): .5, ("a", 3): float("nan")}):
            with self.assertRaises(ValueError):
                review_padded(self.j, self.rows, lambda st, batch: data)

    def test_commit_then_resume(self):
        with TemporaryDirectory() as d:
            kw = dict(journal=Journal(Path(d)/"requests.sqlite"), caller="test",
                      request="resume", revision="r", depth=1)
            good = score(self.query)
            calls = []

            def flaky(s, b):
                calls.append(b)
                if len(calls) == 2:
                    raise ConnectionError
                return good(s, b)

            with self.assertRaises(ConnectionError):
                review_padded(self.j, self.rows, flaky, **kw)
            x = review_padded(self.j, self.rows, flaky, **kw)
            self.assertEqual(x.report.fresh, 1)
            self.assertEqual(x.billed(fresh_only=True), Charge(1, 1, 2, 4, 1))
            replay = review_padded(self.j, self.rows, self.fail, **kw)
            self.assertEqual(replay.billed(fresh_only=True).physical, 0)
            self.assertEqual(x.report.evidence, replay.report.evidence)
            for opt in (dict(per_query=2), dict(depth=2), dict(revision="x")):
                with self.assertRaises(Conflict):
                    review_padded(self.j, self.rows, self.fail, **{**kw, **opt})
            with self.assertRaises(Conflict):
                review_padded(self.j, {**self.rows, ("a", 1): (2,)}, self.fail, **kw)

    def test_orders_and_partial_proofs(self):
        rng = random.Random(319)
        for _ in range(125):
            tasks, rows, q = {}, {}, {}
            size = rng.randint(1, 12)
            for item in range(rng.randint(0, 10)):
                key = str(item)
                v = {i: rng.randint(-6, 6)/8 for i in range(rng.randint(0, 15))}
                rule = Rule(.25, rng.choice(("support", "correction")), rng.choice((-.25, 0., .125)))
                tasks[key] = Task(str(item%3), v, rule)
                for i in v:
                    q[key, i] = rng.randint(-8, 8)/8
                    rows[key, i] = tuple(rng.choices([2, 6, 8], k=rng.randint(1, 3)))
            reader = score(q)
            for limit in (None, 0, 1, 3, 7):
                report = review_padded(tasks, rows, reader, per_query=limit, size=size)
                done = report.report
                ref = review(tasks, reader, per_query=limit, size=size)
                for k, t in tasks.items():
                    ans = done.decisions[k]
                    self.assertEqual(ans.exact, ref.decisions[k].exact)
                    self.assertTrue(limit is None or ans.reads <= limit)
                    if ans.exact:
                        gt = exhaustive(t, {i: q[k, i] for i in t.visual})
                        self.assertEqual((ans.status, ans.site, ans.score), gt)
                for charge, wave in zip(report.charges, done.waves):
                    self.assertLessEqual(charge.issued, size)
                    self.assertEqual(charge.issued, len(wave.pairs))
                    self.assertEqual(charge.required, len({pair[0] for pair in wave.pairs}))
                    self.assertTrue(all(tasks[k].stream == wave.stream for k, _ in wave.pairs))
                    for pairs in [wave.pairs, wave.pairs[:charge.required]]:
                        use = Counter(w for job in pairs for w in rows[job])
                        self.assertEqual(charge.padded, sum(-(-n//w)*w for w, n in use.items()))
                        self.assertEqual(charge.batches, sum(-(-n//w) for w, n in use.items()))


if __name__ == "__main__":
    unittest.main()
