from pathlib import Path
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest

from request_journal import Busy, Conflict, Journal, LeaseLost


class TestRequestJournal(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.now = 10
        self.path = Path(folder.name) / "test.sqlite"
        self.store = Journal(self.path, clock=lambda: self.now)

    def call(self, fn):
        return self.store.run("demo", "job", {"version": "1"}, fn, lease=2)

    def history(self):
        return [(n, k) for n, k, _ in self.store.history("demo", "job")]

    def test_replay_and_namespace(self):
        self.assertEqual(self.call(lambda: None), (None, False, 1))
        reopened = Journal(self.path)
        self.assertEqual(reopened.run("demo", "job", {"version": "1"}, self.fail),
                         (None, True, 1))
        self.assertEqual(reopened.run("other", "job", {"version": "1"}, lambda: 7),
                         (7, False, 1))
        with self.assertRaises(Conflict):
            reopened.run("demo", "job", {"version": "2"}, self.fail)
        self.assertEqual(self.history(), [(1, "started"), (1, "committed"), (1, "replay")])

    def test_real_concurrent_call_and_separate_key(self):
        running = threading.Event()
        proceed = threading.Event()

        def slow():
            running.set()
            self.assertTrue(proceed.wait(10))
            return {"result": "a"}

        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(self.call, slow)
            try:
                self.assertTrue(running.wait(10))
                with self.assertRaises(Busy):
                    self.call(self.fail)
                self.assertEqual(self.store.run("demo", "other", 2, lambda: 3),
                                 (3, False, 1))
            finally:
                proceed.set()
            self.assertEqual(pending.result(), ({"result": "a"}, False, 1))
        self.assertEqual(self.call(self.fail), ({"result": "a"}, True, 1))

    def test_expired_lease_cannot_overwrite(self):
        def original():
            self.now += 3
            self.assertEqual(self.call(lambda: 2), (2, False, 2))
            return 1

        with self.assertRaises(LeaseLost):
            self.call(original)
        self.assertEqual(self.call(self.fail), (2, True, 2))
        self.assertEqual(self.history(), [(1, "started"), (1, "expired"), (2, "started"),
                                         (2, "committed"), (1, "superseded"), (2, "replay")])

    def test_failure_does_not_poison_retry(self):
        with self.assertRaises(ZeroDivisionError):
            self.call(lambda: 1 / 0)
        with self.assertRaises(ValueError):
            self.call(lambda: float("nan"))
        self.assertEqual(self.call(lambda: [3]), ([3], False, 3))
        self.assertEqual(self.history(), [(1, "started"), (1, "failed"), (2, "started"),
                                         (2, "failed"), (3, "started"), (3, "committed")])

    def test_keys_and_validation(self):
        for k in ["", "../x", "task\n", None, "x"*97]:
            with self.assertRaises(ValueError):
                self.store.run("demo", k, {}, self.fail)
        for lease in [0, 90000, float("nan"), True, -1]:
            with self.assertRaises(ValueError):
                self.store.run("demo", "job", {}, self.fail, lease=lease)
        self.assertEqual(self.history(), [])
