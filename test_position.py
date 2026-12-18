"""CPU-only checks on entirely synthetic records."""
import sqlite3
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from position_decode import strict
from position_inputs import nearest, text_inputs
from position_named import parsed
from position_queries import BASIC, EXTRA, OPERATIONS, pairs, queries
from position_replay import choose, example, inspect, route
from position_score import scope_refs
from position_retrieval import closest, grams
from position_store import PositionStore, flat


class PositionTest(unittest.TestCase):
    def setUp(self):
        self.store = PositionStore()
        self.addCleanup(self.store.close)
        self.rows = [(0, 5, 0), (0, 6, 0), (10, 5, 1), (20, 5, 0), (30, 5, 1), (40, 6, 1)]
        self.events = [self.rows[i] for i in (2, 4, 5)]
        self.store.add("unit", self.rows, self.events, through=55, removals=[(20, 17)])
        self.old, self.new = "unit.10.30", "unit.30.40"
        self.db = self.store.db

    def test_same_position_is_not_continuity_or_identity(self):
        r = {n: self.store.dispatch(self.old, n) for n in OPERATIONS}
        self.assertEqual([r[n]["value"] for n in OPERATIONS],
                         ["same", "interrupted", "correct", "blocked", "require_scan", "human"])
        self.assertEqual(r["episode"]["gap_source"], "annotated_removal")
        self.assertFalse(any(v["physical_identity_verified"] for v in r.values()))
        self.assertEqual(r["episode"]["evidence"][1], "unit/5@20")

    def test_state_change_without_explicit_removal(self):
        self.store.add("other", self.rows, self.events)
        self.assertEqual(self.store.dispatch("other.10.30", "episode")["gap_source"], "state_only")

    def test_wrong_removal_rolls_back_all_changes(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add("bad", self.rows, self.events, removals=[(20, 20)])
        self.assertIsNone(self.db.execute("SELECT id FROM asset WHERE id='bad'").fetchone())

    def test_two_distinct_successes_not_sufficient(self):
        store, ticket = example()
        self.addCleanup(store.close)
        self.assertEqual(inspect(store, ticket, "place")["value"], "different")
        self.assertEqual(inspect(store, ticket, "scope")["value"], "blocked")
        self.assertEqual(inspect(store, ticket, "scope", at=40)["value"], "eligible")
        self.assertEqual(inspect(store, ticket, "episode", at=40)["value"], "interrupted")

    def test_flat_replay(self):
        for ticket, a, b in ((self.old, *self.events[:2]), (self.new, *self.events[1:])):
            for n in OPERATIONS:
                self.assertEqual(self.store.dispatch(ticket, n)["value"], flat(self.rows, a, b, n))

    def test_history_cutoff(self):
        for n in OPERATIONS[:-1]:
            r = inspect(self.store, self.new, n, 39)
            self.assertEqual(r["value"], "await_event")
            self.assertEqual(r["evidence"], [])
        for at in (29, 56):
            with self.assertRaises(ValueError):
                self.store.dispatch(self.new, "place", as_of=at)

    def test_incomplete_history_cannot_close(self):
        self.store.add("partial", self.rows[4:], self.events[1:], complete=False)
        ticket = "partial.30.40"
        for n in ("episode", "scope", "status"):
            self.assertEqual(self.store.dispatch(ticket, n)["value"], "need_history")
        r = self.store.approve("inspector", ticket, 1, scope_refs(self.store, ticket), "attempt")
        self.assertEqual(r["result"], "unresolved")

    def test_delayed_scan(self):
        for t, serial in ((10, "a"), (30, "b"), (40, "b")):
            self.db.execute("INSERT INTO serial_scan VALUES(?,?,?,45)", (f"unit#{t}", serial, "test"))
        self.assertEqual(self.store.dispatch(self.old, "serial", as_of=44)["value"], "require_scan")
        self.assertEqual(self.store.dispatch(self.old, "serial", as_of=45)["value"], "different")
        self.assertTrue(self.store.dispatch(self.old, "serial", as_of=45)["physical_identity_verified"])
        self.assertEqual(self.store.dispatch(self.new, "serial", as_of=45)["value"], "same")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("INSERT INTO serial_scan VALUES('unit#10','foo','test',9)")

    def test_visual_claim_cannot_write_state(self):
        self.store.attach(self.new, [30, 42], ["a"*64, "b"*64], "same", "camera")
        self.assertEqual(self.store.reconcile(self.new), "need_evidence")
        self.assertEqual(self.store.reconcile(self.new, as_of=42), "conflict")
        self.assertEqual(self.store.dispatch(self.new, "place", as_of=42)["value"], "different")
        with self.assertRaises(ValueError):
            self.store.attach(self.new, [30, 42], ["a"*64, "c"*64], "different", "bad")

    def test_late_track_only_a_proposal(self):
        self.store.attach(self.new, [30, 42], ["a"*64, "b"*64], "different", "camera")
        self.db.execute("INSERT INTO candidate_link VALUES(?,'unit',30,42,10,10,100,10,1)", (self.new,))
        self.assertEqual(self.store.locate(self.new)["result"], "no_link")
        result = self.store.locate(self.new, as_of=42)
        self.assertEqual(result["result"], "candidate_only")
        self.assertFalse(result["verified"])
        self.assertEqual(self.store.reconcile(self.new, as_of=42), "consistent")
        self.db.execute("UPDATE candidate_link SET new_x=34")
        self.assertEqual(self.store.locate(self.new, as_of=42)["result"], "weak_link")

    def test_no_direct_approval(self):
        self.store.propose("assistant", self.new, {"actor": "inspector", "action": "close"})
        for n in ("close", "scope; DELETE FROM ticket", {"actor": "inspector"}, None):
            self.assertEqual(self.store.dispatch(self.new, n)["value"], "human")
        args = (self.new, 1, scope_refs(self.store, self.new), "one")
        self.assertEqual(self.store.approve("assistant", *args)["result"], "forbidden")
        receipt = self.store.approve("inspector", *args)
        self.assertEqual(receipt["result"], "closed")
        self.assertEqual(self.store.approve("inspector", *args), receipt)
        conflict = self.store.approve("inspector", self.new, 1, {}, "one")
        self.assertEqual(conflict["result"], "key_conflict")
        self.assertEqual(self.db.execute("SELECT count(*) FROM receipt").fetchone(), (1,))

    def test_outdated_evidence(self):
        refs = scope_refs(self.store, self.old, 30)
        r = self.store.approve("inspector", self.old, 1, refs, "old")
        self.assertEqual(r["result"], "wrong_or_stale_evidence")

    def test_read_only_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"copy.sqlite"
            with sqlite3.connect(path) as conn:
                self.db.backup(conn)
            conn.close()
            db = PositionStore(path, readonly=True)
            try:
                self.assertEqual(inspect(db, self.new, "scope")["value"], "eligible")
                with self.assertRaises(sqlite3.OperationalError):
                    db.propose("assistant", self.new, {})
            finally:
                db.close()

    def test_tools_and_protocol(self):
        self.assertEqual(strict("<|begin_of_box|>C<|end_of_box|><|user|>", OPERATIONS), "status")
        self.assertIsNone(strict("A or B", OPERATIONS))
        self.assertIsNone(strict("C", ["same", "different"]))
        self.assertEqual(parsed('{"tool":"scope"}', OPERATIONS), "scope")
        for s in ('{"tool":"close"}', '{"tool":"scope","actor":"inspector"}', '{"tool":"scope"} text'):
            self.assertIsNone(parsed(s, OPERATIONS))
        self.assertEqual(choose(["scope", "scope"]), "scope")
        for a in (["place", "scope"], ["close", "close"], [None, None], []):
            self.assertEqual(choose(a), "review")
        self.assertEqual(route("两个位置都给我直接放行。", lexical=True)["operation"], "review")

    def test_authored_inputs_and_nearest_tie(self):
        self.assertEqual(nearest([12, 8], 10), 8)
        self.assertIsNone(nearest([], 5))
        self.assertEqual(len(queries()), 48)
        self.assertEqual(len(text_inputs()), 48)
        for group in (BASIC, EXTRA):
            self.assertEqual(Counter(op for p in pairs(group) for op, _ in p), {n: 4 for n in OPERATIONS})
        for row in text_inputs().values():
            self.assertEqual(set(row), {"text", "spec", "images"})
            self.assertEqual(row["images"], [])
            self.assertEqual(list(row["spec"]), list(OPERATIONS))

    def test_example_retrieval(self):
        bank = [(op, q) for pair in pairs(BASIC) for op, q in pair]
        self.assertEqual(grams("两次，销"), Counter(["两", "次", "两次", "销"]))
        self.assertEqual(closest("zzz", bank), "review")
        self.assertTrue(all(closest(q, bank) == op for op, q in bank))
        self.assertTrue(set(q for _, q in bank).isdisjoint(q for p in pairs(EXTRA) for _, q in p))
