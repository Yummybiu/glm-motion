import itertools
import json
from pathlib import Path
import unittest

from overlap_audit import CONSISTENT, aggregate, audit_overlap, source_pairs


class TestOverlaps(unittest.TestCase):
    ids = ("A", "B", "C", "D")

    def check(self, center, pred, direction=1, observed=None, flags=None):
        return audit_overlap(self.ids, center, center if observed is None else observed,
                             [True] * 4 if flags is None else flags, direction, pred)

    def test_same_clip_ids_despite_position_change(self):
        r = self.check([50, 20, 100, 40], [1, 0])
        self.assertEqual(r["kind"], "shared")
        self.assertEqual(r["predicted"], (("B", "C"),) * 2)
        self.assertEqual((r["joint"], r["answer"]), (1, 1))

    def test_fixed_slot_is_consistent_but_wrong(self):
        r = self.check([50, 20, 100, 40], [0, 0])
        self.assertEqual((r["conflict"], r["left"], r["right"]), (0, 0, 1))

    def test_exhaustive_consistency(self):
        legal = set()
        for diffs in itertools.product((0, 80), repeat=3):
            c = list(itertools.accumulate(diffs, initial=0))
            correct = [p for p in itertools.product(range(3), repeat=2)
                       if self.check(c, p)["joint"]]
            self.assertEqual(len(correct), 1)
            legal.add(correct[0])
        self.assertEqual(legal, CONSISTENT)
        self.assertEqual(set(itertools.product(range(3), repeat=2)) - legal,
                         {(1, 1), (1, 2), (2, 0)})

    def test_negative_requires_full_coverage(self):
        r = self.check([0, 0, 0, 0], [2, 2], observed=[0, 0, 0, None])
        self.assertEqual(r["kind"], "reject")
        self.assertEqual((r["answer"], r["left"], r["right"]), (1, 1, 0))

    def test_positive_requires_local_support(self):
        c = [100, 120, 20, 10]
        r = self.check(c, [1, 0], -1, flags=[False, True, True, False])
        self.assertEqual(r["joint"], 1)
        r = self.check(c, [1, 0], -1, observed=[100, 98, 19, 10])
        self.assertEqual((r["answer"], r["possible"]), (1, 0))

    def test_two_other_kinds_and_aggregate(self):
        a = self.check([100, 0, 0, 0], [0, 2], -1)
        b = self.check([0, 100, 100, 200], [2, 1])
        self.assertEqual([a["kind"], b["kind"]], ["one", "different"])
        self.assertEqual(aggregate(iter([a, b])),
                         dict(n=2, possible=2, answer=1, joint=1,
                              only_left=0, only_right=1, neither=0, conflict=0))

    def test_reject_invalid_inputs(self):
        for bad in ([2], [0, 3], [1, None], [0, False]):
            with self.assertRaises(ValueError):
                source_pairs(self.ids, bad)
        with self.assertRaises(ValueError):
            source_pairs("ABBA", (1, 0))
        with self.assertRaises(ValueError):
            self.check([0, None, 2, 3], (1, 0))
        with self.assertRaises(ValueError):
            self.check([0, 1, 2, 3], (1, 0), flags=[0, 1, 1, 1])
        with self.assertRaises(ValueError):
            self.check([0, 1, 2, 3], (1, 0), direction=0)

    def test_anonymous_aggregates(self):
        data = json.loads((Path(__file__).parent / "reports" / "overlap_audit.json").read_bytes())
        for run in data["scopes"].values():
            base = run["methods"]["cv_coverage"]["shared"]["joint"]
            for r in run["methods"].values():
                e = r["events"]
                self.assertEqual(e["uses"], run["queries"] - run["negative"])
                self.assertEqual(e["uses"] - e["n"], r["shared"]["n"])
                self.assertEqual(e["count"] - e["any_hit"], r["shared"]["joint"])
                self.assertEqual(e["any_hit"] - e["every_hit"],
                                 r["shared"]["only_left"] + r["shared"]["only_right"])
                self.assertLessEqual(r["joint"] - e["count"] + r["fp"], run["negative"])
                self.assertEqual(r["all"]["n"], sum(r[k]["n"] for k in
                                 ("shared", "one", "different", "reject")))
                self.assertEqual(r["shared"]["wins"] - r["shared"]["losses"],
                                 r["shared"]["joint"] - base)
                for k in ("all", "shared", "one", "different", "reject", "apart_shared",
                          "unique_stable_available"):
                    z = r[k]
                    self.assertLessEqual(z["joint"], min(z["possible"], z["answer"]))
                    self.assertEqual(z["n"], z["joint"] + z["only_left"] +
                                     z["only_right"] + z["neither"])
        change = data["against_cv_coverage"]
        repairs = change["rescued_twice"]
        self.assertEqual(repairs["gain_n"], repairs["n"] + change["both_repairs"])
        self.assertLessEqual(change["both_repairs"], repairs["every_hit"])


if __name__ == "__main__":
    unittest.main()
