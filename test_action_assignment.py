import json
from pathlib import Path
import unittest

from action_assignment import compare, audit


class AssignmentTests(unittest.TestCase):
    def test_shared_preference(self):
        score = compare([[10, 7], [13, 12]])
        self.assertEqual(score, dict(assignment=1, tied=0, both=0, same_clip=1))
        self.assertEqual(compare([[10, 7], [8, 12]])["both"], 1)
        self.assertEqual(compare([[2, 1], [2, 1]])["tied"], 1)
        self.assertEqual(compare([[2, 1], [2, 1]])["assignment"], 0)
        with self.assertRaises(ValueError):
            compare([[1, 2], [float("nan"), 3]])
        with self.assertRaises(ValueError):
            compare([[1], [2]])

    def test_paired_changes(self):
        row = dict(source=1, pair=1, baseline=[[0, 1], [1, 0]], candidate=[[3, 0], [2, 1]])
        with self.assertRaises(ValueError):
            audit([row, row])
        with self.assertRaises(ValueError):
            audit([])
        results = audit([row, dict(row, source=2)])
        self.assertEqual(results["changes"]["assignment"], {"wins": 2, "losses": 0})
        self.assertEqual(results["changes"]["both"], {"wins": 0, "losses": 0})

    def test_counts(self):
        data = json.loads((Path(__file__).parent / "reports" / "action_assignment.json").read_bytes())
        for width, n in (("1", 52), ("2", 30)):
            current = data[width]
            self.assertEqual(current["pairs"], n)
            self.assertEqual(current["sources"], 5)
            for k in ("assignment", "both"):
                d = current["changes"][k]
                self.assertEqual(current["counts"]["baseline"][k] + d["wins"] - d["losses"],
                                 current["counts"]["candidate"][k])
            for stats in current["counts"].values():
                self.assertLessEqual(stats["both"], stats["assignment"])
                self.assertLessEqual(stats["assignment"] + stats["tied"], n)
                self.assertLessEqual(stats["same_clip"] + stats["both"], n)
