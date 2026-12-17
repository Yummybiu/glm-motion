"""Offline tests with small generated records and no model downloads."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from evidence_chinese import decode
from evidence_natural import prefix
from evidence_frames import select, state_labels
from evidence_glm import parse_tool
from evidence_replay import compatible, letter, remap
from evidence_score import answer, gains, metric, natural, replacement
from evidence_specialist import loose_change
from review_audit import one
from review_store import ReviewStore, model_proposal, replay, seed


CALL = ("<tool_call>inspect_pair\n<arg_key>before</arg_key><arg_value>1</arg_value>"
        "<arg_key>after</arg_key><arg_value>6</arg_value></tool_call><|observation|>")


class AssayTest(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(parse_tool(CALL), (1, 6))
        self.assertIsNone(parse_tool("说明\n"+CALL))
        self.assertEqual(compatible("说明\n"+CALL), (1, 6))
        self.assertEqual(remap((1, 6)), (3, 4))
        for bad in (CALL+CALL, CALL+"外部命令", CALL.replace("after", "before"),
                    CALL.replace(">1<", ">4<"), CALL.replace(">6<", ">1<"),
                    CALL.replace("inspect_pair", "run"), "<fake>"+CALL):
            self.assertIsNone(compatible(bad))

    def test_answer_format(self):
        self.assertEqual(letter("<|begin_of_box|>B<|end_of_box|><|user|>"), "B")
        self.assertIsNone(letter("A and B"))
        self.assertEqual(decode("<|begin_of_box|>看不清<|end_of_box|><|user|>"), "看不清")
        self.assertEqual(decode("是，或许不是"), "格式异常")
        a = dict(raw="A", post_box=1.)
        b = dict(raw="B", post_box=-1.)
        self.assertIsNone(answer([a, a])["stable"])
        self.assertIs(answer([a, b])["stable"], True)
        self.assertIs(answer([b, a])["stable"], False)

    def test_labels(self):
        def state(t, first, second):
            return [f"{t:06d}.jpg", str(first), str(second)] + ["0"]*9
        rows = [state(0, -1, 0), state(14, 0, 1), state(16, 1, 1)]
        item = state_labels(rows, [10, 11, 12, 13, 14, 15])
        self.assertFalse(item["local"])
        self.assertTrue(item["global_label"])
        item = state_labels(rows, [10, 11, 12, 13, 14, 16])
        self.assertTrue(item["local"])
        self.assertEqual(item["compatible_pairs"], [[1, 6], [2, 6], [3, 6]])

    def test_gains(self):
        self.assertEqual(gains([True, False], [True, True], [False, False]), {"fixed": 1, "broken": 1})
        self.assertEqual(metric([False, True], [None, True])["hits"], 1)

    def test_paired_interventions(self):
        import hashlib
        self.assertIn("before 为 2，after 为 6", prefix((2, 6)))
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            for name in ("chinese", "intervention", "natural"):
                (base/name).mkdir()
            private = {}
            def calls(s):
                return [{"tokens": 10, "visual": 7, "prompt_sha": "context", "raw": s}]*2
            for t, d in (("a", "b"), ("b", "a")):
                private[t] = {"chinese": {"native": ["是", "是"]}, "label": t == "a", "clip": t}
                old = json.dumps({"runs": {"native": calls("是")}}).encode()
                key = hashlib.sha256(old).hexdigest()
                (base/"chinese"/(t+".json")).write_bytes(old)
                (base/"intervention"/(t+".json")).write_text(
                    json.dumps(dict(source=key, records=calls("看不清"))))
                (base/"natural"/(t+".json")).write_text(json.dumps(
                    dict(source=key, donor=d, substitute=calls("是"), delayed=calls("否"))))
            params = base, ["a", "b"], [True, False], private
            self.assertEqual(replacement(*params)["both_unchanged"], 0)
            checks = natural(*params)
            self.assertEqual(checks["substitute"]["unchanged_both"], 2)
            self.assertEqual(checks["delayed"]["active_vs_delayed"], dict(fixed=1, broken=1))

    def test_fallback_and_alignment(self):
        f = [dict(hand_sharp=a, center=b, object_hand=v) for a, b, v in
             [(0, 1, 0), (9, 2, 0), (1, 3, 0), (3, 3, .1), (1, 2, 1), (0, 1, 0)]]
        self.assertEqual(select(f, "object_hand"), [2, 5])
        self.assertEqual(select(f, "center"), [3, 4])
        row = lambda x: [{"bb_conf": "0.9", "bb_class": str(x)}]
        self.assertTrue(loose_change({8: row(3), 2: row(23)}))
        self.assertFalse(loose_change({2: row(3), 8: row(23)}))


class OntologyTest(unittest.TestCase):
    def setUp(self):
        self.s = ReviewStore()
        self.addCleanup(self.s.close)
        seed(self.s, [("front", 830, "incorrect"), ("front", 2173, "unfinished"),
                      ("front", 2298, "correct"), ("rear", 1566, "incorrect")], "car1", 2565, "fixture")
        self.front = {"front": "front@2298"}

    def test_history(self):
        self.assertFalse(self.s.explain("T1", 2200)["scope_satisfied"])
        self.assertTrue(self.s.explain("T1", 2298)["scope_satisfied"])
        self.assertFalse(self.s.explain("T3")["scope_satisfied"])
        with self.assertRaises(ValueError):
            self.s.explain("T1", 2600)

    def test_proposal_is_not_a_fact(self):
        self.s.propose("assistant", "T3", {"state": "correct", "verified": True})
        self.assertFalse(self.s.explain("T3")["scope_satisfied"])
        self.assertEqual(self.s.approve("assistant", "T1", 1, self.front, "k")["result"], "forbidden")
        self.assertEqual(self.s.approve("inspector", "T2", 1, {"rear": "front@2298"}, "q")["result"],
                         "wrong_or_stale_evidence")
        self.assertEqual(self.s.approve("inspector", "T3", 1, self.front, "p")["result"], "scope_mismatch")

    def test_cross_asset(self):
        with self.s.db:
            self.s.db.execute("INSERT INTO asset VALUES('car2',3000)")
            self.s.db.execute("INSERT INTO part VALUES('other','car2','front_chassis')")
        with self.assertRaises(sqlite3.IntegrityError):
            with self.s.db:
                self.s.db.execute("INSERT INTO scope VALUES('T1','other','car1')")

    def test_stale_observation_and_recurrence(self):
        with self.s.db:
            self.s.db.execute("INSERT INTO observation VALUES('f2','front',2300,'incorrect','test',1)")
            self.s.db.execute("INSERT INTO observation VALUES('f3','front',2340,'correct','GLM',0)")
        self.assertEqual(self.s.approve("inspector", "T1", 1, self.front, "k")["result"],
                         "wrong_or_stale_evidence")
        part = self.s.explain("T1")["parts"][0]
        self.assertFalse(part["ready"])
        self.assertEqual(part["last_repair_evidence"], ["front@830", "front@2298"])

    def test_missing_or_too_old(self):
        with self.s.db:
            self.s.db.execute("UPDATE observation SET verified=0 WHERE part='rear'")
            self.s.db.execute("INSERT INTO observation VALUES('old','front',1400,'correct','test',1)")
        self.assertFalse(self.s.explain("T1", 1600)["scope_satisfied"])
        self.assertEqual(self.s.explain("T2")["parts"][0]["state"], "unknown")
        self.assertEqual(self.s.approve("inspector", "T2", 1, {"rear": None}, "a")["result"], "unresolved")

    def test_idempotency_and_actor(self):
        result = self.s.approve("inspector", "T1", 1, self.front, "k")
        self.assertEqual(result["result"], "closed")
        self.assertEqual(result, self.s.approve("inspector", "T1", 1, self.front, "k"))
        self.assertEqual(self.s.approve("inspector", "T1", 1, self.front, "n")["result"], "stale_ticket")
        with self.s.db:
            self.s.db.execute("INSERT INTO staff VALUES('other','reviewer')")
        self.assertEqual(self.s.approve("other", "T1", 1, self.front, "k")["result"], "key_conflict")
        self.assertEqual(self.s.db.execute("SELECT count(*) FROM receipt").fetchone()[0], 1)

    def test_demo(self):
        data = replay(":memory:")
        self.assertEqual(data["writes"], 1)
        self.assertEqual([r["status_now"] for r in data["tickets"]], ["closed", "open", "open"])

    def test_trace_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.json"
            job = dict(clip="example", selected=[2, 5], times=[1, 2, 3, 4, 5, 6], label=True,
                       generated={"native": {"first": False, "second": True}})
            path.write_text(json.dumps({"t": job}))
            proposal = model_proposal(path, "example", 10)
            self.assertEqual(proposal["selected_frames"], [2, 5])
            self.assertNotIn("label", proposal)
            self.assertIsNone(proposal["part"])
            self.assertFalse(proposal["verified"])

    def test_joint_backfill(self):
        def row(t, left, right):
            return [f"{t:06d}.jpg", str(left), str(right)] + ["0"]*9
        first = row(0, -1, 0)
        later = row(5, 1, -1)
        self.assertTrue(one([first, later])["any_fixed_but_open"])
        self.assertTrue(one([first, later, row(8, 1, 0)])["only_unfinished"])
        self.assertTrue(one([first, later, row(9, 1, 1)])["scope_closed"])
        self.assertIsNone(one([row(0, 0, 1)]))


if __name__ == "__main__":
    unittest.main()
