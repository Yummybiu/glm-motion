import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from batch_read import BudgetError, read_batches
from request_journal import Busy, Conflict, Journal


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "session.db"
        self.calls = []

    def run_plan(self, **changes):
        def worker(group):
            self.calls.append(group)
            return list(group)

        config = dict(caller="user", request="r1", revision="a",
                      items=list("abcde"), batch_size=2, limit=5, read=worker)
        config.update(changes)
        return read_batches(Journal(self.file), **config)

    def test_resume_after_disconnect(self):
        def flaky(group):
            self.calls.append(group)
            if len(self.calls) == 2:
                raise ConnectionError
            return list(group)

        with self.assertRaises(ConnectionError):
            self.run_plan(read=flaky)
        recovered = self.run_plan()
        self.assertEqual((recovered.selected, recovered.fresh, recovered.resumed),
                         (5, 3, 2))
        self.assertEqual([b.attempt for b in recovered.batches], [1, 2, 1])
        self.assertEqual(self.calls, [("a", "b"), ("c", "d"), ("c", "d"), ("e",)])
        self.assertEqual(self.run_plan().fresh, 0)
        self.assertEqual(len(self.calls), 4)

    def test_bounds_before_spending(self):
        with self.assertRaises(BudgetError) as ctx:
            self.run_plan(limit=4)
        self.assertEqual((ctx.exception.required, ctx.exception.allowed), (5, 4))
        self.assertFalse(self.calls)
        self.assertEqual(self.run_plan().fresh, 5)

    def test_contract(self):
        for changes in [dict(items="abc"), dict(items=[""]), dict(items=[[]]),
                        dict(caller=""), dict(request=1), dict(items=["a", "a"]),
                        dict(limit=True), dict(limit=-1), dict(batch_size=False),
                        dict(batch_size=0), dict(batch_size=2.5), dict(revision=""),
                        dict(read=None), dict(validate=3)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_plan(**changes)
        self.assertFalse(self.calls)

    def test_zero(self):
        self.assertEqual(self.run_plan(items=[], limit=0).selected, 0)
        self.assertFalse(self.calls)

    def test_revision(self):
        self.run_plan()
        for changes in [dict(items=list("abced")), dict(revision="b"),
                        dict(batch_size=3), dict(limit=6)]:
            with self.subTest(changes=changes), self.assertRaises(Conflict):
                self.run_plan(**changes)
        self.assertEqual(len(self.calls), 3)

    def test_isolation(self):
        self.run_plan()
        self.assertEqual(self.run_plan(caller="other").fresh, 5)
        self.assertEqual(self.run_plan(request="other").fresh, 5)
        self.assertEqual(self.run_plan().resumed, 5)

    def test_reject_reply(self):
        def validate(group, reply):
            if list(group) != reply:
                raise RuntimeError

        with self.assertRaises(RuntimeError):
            self.run_plan(read=lambda _: [], validate=validate)
        passed = self.run_plan(validate=validate)
        self.assertEqual(passed.fresh, 5)
        self.assertEqual(passed.batches[0].attempt, 2)
        self.assertEqual(self.run_plan(validate=validate).resumed, 5)

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            self.run_plan(read=lambda _: float("nan"))
        self.assertEqual(self.run_plan().fresh, 5)

    def test_partial_not_promoted(self):
        def fail(group):
            if group[0] == "e":
                raise RuntimeError
            return list(group)

        with self.assertRaises(RuntimeError):
            self.run_plan(read=fail)
        with self.assertRaises(Conflict):
            self.run_plan(items=list("abcdx"))
        self.assertEqual(self.run_plan().fresh, 1)

    def test_damaged_receipt(self):
        self.run_plan()
        conn = sqlite3.connect(self.file)
        try:
            conn.execute("UPDATE tasks SET result=? WHERE rid='0'",
                         ('{"batch":"bad","value":[],"checksum":"bad"}',))
            conn.commit()
        finally:
            conn.close()
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.run_plan()

    def test_simultaneous(self):
        started, go = threading.Event(), threading.Event()

        def block(group):
            started.set()
            self.assertTrue(go.wait(10))
            return list(group)

        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.run_plan, read=block)
            try:
                self.assertTrue(started.wait(10))
                with self.assertRaises(Busy):
                    self.run_plan()
            finally:
                go.set()
            self.assertEqual(first.result().fresh, 5)
        self.assertFalse(self.calls)
