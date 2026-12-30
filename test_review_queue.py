import random
import tempfile
import unittest
from pathlib import Path

from request_journal import Journal, Conflict
from review_queue import Task, review
from verified_rerank import Ranking, Rule


def reader(scores):
    def read(stream, jobs):
        return {key: scores[key[0]][key[1]] for key in reversed(jobs)}
    return read


class BatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Journal(Path(folder.name) / "log.db")
        self.kw = dict(journal=self.log, caller="one", request="item", revision="v1")
        self.q = {"a": Task("hold", {10: 1., 20: .9, 30: -.3}, Rule(.2)),
                  "b": Task("touch", {8: 1.}, Rule(.2)),
                  "c": Task("hold", {9: .8}, Rule(.2))}
        self.values = {"a": {10: -.19, 20: .18}, "b": {8: -.3}, "c": {9: .2}}
        self.read = reader(self.values)

    def test_mixed(self):
        r = review(self.q, self.read)
        self.assertEqual([(b.stream, b.pairs) for b in r.waves],
                         [("hold", (("a", 10), ("c", 9))), ("touch", (("b", 8),)),
                          ("hold", (("a", 20),))])
        self.assertEqual((r.reads, r.fresh), (4, 4))
        self.assertEqual(r.decisions["a"].site, 20)
        self.assertEqual(r.evidence["a"], ((10, -.19), (20, .18)))

    def test_resumed_after_failure(self):
        calls = []

        def fail(s, pairs):
            calls.append(pairs)
            if s == "touch":
                raise ConnectionError()
            return self.read(s, pairs)

        with self.assertRaises(ConnectionError):
            review(self.q, fail, **self.kw)
        out = review(dict(reversed(list(self.q.items()))), self.read, **self.kw)
        self.assertEqual(out.fresh, 2)
        self.assertEqual([w.attempt for w in out.waves], [1, 2, 1])
        replay = review(self.q, self.fail, **self.kw)
        self.assertEqual(replay.decisions, out.decisions)
        self.assertEqual(replay.fresh, 0)

    def test_no_cached_garbage(self):
        for invalid in [None, {}, {("a", 10): 1, ("c", 9): float("nan")},
                        {("a", 10.): .1, ("c", 9): .4},
                        {("wrong", 10): .2, ("c", 9): .7}]:
            with self.assertRaises(ValueError):
                review(self.q, lambda *args: invalid, **self.kw)
        out = review(self.q, self.read, **self.kw)
        self.assertEqual(out.fresh, 4)

    def test_request_identity(self):
        review(self.q, self.read, **self.kw)
        for opts in [dict(revision="v2"), dict(size=1), dict(stride=2), dict(per_query=1)]:
            with self.assertRaises(Conflict):
                review(self.q, self.fail, **{**self.kw, **opts})
        for changed in [Task("other", {9: .8}, Rule(.2)), Task("hold", {9: .9}, Rule(.2)),
                        Task("hold", {9: .8}, Rule(.9))]:
            with self.assertRaises(Conflict):
                review({**self.q, "c": changed}, self.fail, **self.kw)
        r = review(self.q, self.read, **{**self.kw, "caller": "two"})
        self.assertEqual(r.fresh, 4)

    def test_incomplete(self):
        plan = review(self.q, self.read, per_query=1)
        self.assertEqual(plan.decisions["a"].status, "review")
        self.assertIsNone(plan.decisions["a"].site)
        self.assertEqual(plan.reads, 3)
        self.assertEqual(review(self.q, self.fail, per_query=0).reads, 0)
        self.assertEqual(review({}, self.fail).decisions, {})

    def test_ragged_rows_and_partial_strides(self):
        rng = random.Random(12)
        grid = [-1., -.25, 0., .25, 1.]
        for size in [1, 3, 4, 9]:
            for width in range(1, size+1):
                for mode in ["support", "correction"]:
                    qs = {}
                    q = {}
                    for i in range(19):
                        k = str(i)
                        vis = {j: rng.choice(grid) for j in range(rng.randrange(15))}
                        qs[k] = Task(str(i%3), vis, Rule(.25, mode))
                        q[k] = {j: rng.choice(grid) for j in vis}
                    for limit in [0, 1, 5, None]:
                        out = review(qs, reader(q), size=size, stride=width, per_query=limit)
                        for w in out.waves:
                            self.assertLessEqual(len(w.pairs), size)
                            self.assertTrue(all(qs[k].stream == w.stream for k, _ in w.pairs))
                        for k, task in qs.items():
                            ref = Ranking(task.visual, task.rule)
                            x = ref.run(lambda ids: {j: q[k][j] for j in ids},
                                        batch=width, limit=limit)
                            self.assertEqual(out.decisions[k], x)
                            self.assertEqual(out.evidence[k], ref.evidence)

    def test_invalid(self):
        for kw in [dict(size=0), dict(stride=9), dict(stride=False), dict(per_query=1.5),
                   dict(caller="x"), dict(journal=self.log)]:
            with self.assertRaises(ValueError):
                review(self.q, self.fail, **kw)
        for qs in [{"": self.q["a"]}, {"x": Task("", {}, Rule(1))}]:
            with self.assertRaises(ValueError):
                review(qs, self.fail)


if __name__ == "__main__":
    unittest.main()
