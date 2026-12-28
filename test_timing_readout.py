import json
from pathlib import Path
import unittest

from timing_readout import compare


def fixture():
    return [dict(k="example", i=0, j=1, sign=s, m=f"{d}_{p}",
                 ts=[10, 20, 30], center=[0, 80, 0], at=[0, 80, 0],
                 hits=[True] * 3, meas=[0, 80, 0], pred=0 if s == 1 or d == "glm" else 1)
            for p in ("body", "diff") for d in ("cv", "glm") for s in (1, -1)]


class TimingReadoutTest(unittest.TestCase):
    def test_direction_and_weak_reference(self):
        result = compare(reversed(fixture()))
        self.assertEqual(result["methods"]["cv_body"]["two_joint"], 1)
        self.assertEqual(result["methods"]["glm_body"]["two_first_twice"], 1)
        self.assertEqual(result["methods"]["glm_body"]["two_joint"], 0)
        self.assertEqual(result["contrasts"]["glm_diff_vs_cv_diff"]["shared_loss"], 1)

    def test_timing_changes_only_evidence(self):
        rows = fixture()
        for r in rows:
            if r["m"].endswith("_body"):
                r.update(ts=[11, 21, 31], hits=[False, True, True])
        c = compare(rows)["contrasts"]["cv_diff_vs_cv_body"]
        self.assertEqual((c["win"], c["exclusive_win"], c["shared_win"]), (1, 1, 0))

    def test_no_match_needs_all_frames(self):
        rows = fixture()
        for r in rows:
            r.update(center=[0] * 3, meas=[0] * 3, at=[None, 0, 0],
                     pred=2 if r["m"].startswith("cv_") else 1)
        result = compare(rows)["methods"]
        self.assertEqual(result["cv_diff"]["none_pairs"], 1)
        self.assertEqual(result["cv_diff"]["joint"], 0)
        self.assertEqual(result["glm_body"]["false_positive"], 2)

    def test_unpaired_or_duplicate(self):
        a = fixture()
        for rows in ([], a[:-1], a[::2], a + a[:1]):
            with self.assertRaises(ValueError):
                compare(rows)

    def test_reject_bad_fields(self):
        for patch in [dict(center=[0, 79, 0]), dict(meas=[0] * 3), dict(exists=0),
                      dict(ts=[1, 2, 2]), dict(hits=[1, 1, 1]), dict(pred=True),
                      dict(at=[0, 80, 1]), dict(meas=[0, 80, None]), dict(sign=0)]:
            rows = fixture()
            rows[0].update(patch)
            with self.assertRaises(ValueError):
                compare(rows)

    def test_direction_specific_views(self):
        a = fixture()
        for r in a:
            if r["sign"] == -1:
                r.update(ts=[11, 20, 30])
        with self.assertRaises(ValueError):
            compare(a)

    def test_report_consistency(self):
        data = json.loads((Path(__file__).parent / "reports/timing_readout.json").read_bytes())
        methods = data["methods"]
        for x in methods.values():
            self.assertEqual(x["n"], 6768)
            self.assertEqual(x["positives"], 1243)
            self.assertLessEqual(x["joint"], x["supported"])
            self.assertEqual(sum(x[c + "_pairs"] for c in ("none", "one", "two")), x["n"] // 2)
            for c in ("none", "one", "two"):
                self.assertLessEqual(x[c + "_joint"], x[c + "_supported"])
                self.assertLessEqual(x[c + "_supported"], x[c + "_pairs"])
        for name, x in data["contrasts"].items():
            left, right = (methods[m] for m in name.split("_vs_"))
            self.assertEqual(x["win"] - x["loss"], left["joint"] - right["joint"])
            for d in ("win", "loss"):
                self.assertEqual(x[d], x["exclusive_" + d] + x["shared_" + d])
                self.assertEqual(x[d], sum(x[d + "_gold_" + str(g)] for g in range(3)))
            self.assertEqual(x["win"] - x["win_gold_2"] - x["loss"] + x["loss_gold_2"],
                             left["positive_joint"] - right["positive_joint"])


if __name__ == "__main__":
    unittest.main()
