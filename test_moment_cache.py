import copy
import json
from pathlib import Path
import unittest

from moment_cache import margin, nearest, schedule, summarize


class CacheAuditTests(unittest.TestCase):
    def test_use_source_time(self):
        self.assertEqual(nearest([0, .5, .98], .25), 0)
        self.assertEqual(nearest([0, .5, .98], .8), 2)
        self.assertEqual(schedule([0, .5, 1, 1.5, 2], 1), [(0, (0, 1, 2, 3))])
        self.assertEqual(schedule([0, 2], 2)[0][1], (0, 0, 1, 1))
        for bad in ([0, 1, 1, 2], [1], [0, 1.9]):
            with self.assertRaises(ValueError):
                schedule(bad, 3)

    def test_margin_and_charges(self):
        self.assertEqual(margin([[4, 2], [2, 4]]), 2)
        self.assertEqual(margin([[4, 2], [4, 2]]), 0)
        row = dict(window=0, query=0, cache_s=2, layout_batch_s=.25, cache_bytes=64,
                   normal=dict(ab=[[4, 2], [2, 4]], seconds=1),
                   hot=dict(ab=[[3, 2], [4, 2]], seconds=.5))
        other = copy.deepcopy(row)
        other["query"] = 1
        other["hot"]["ab"] = row["normal"]["ab"]
        out = summarize([row, other])
        self.assertEqual((out["all_four_equal"], out["flips"]), (1, 1))
        self.assertEqual(out["cached_total_s"], 3.25)
        with self.assertRaises(ValueError):
            summarize([row, row])
        other["window"] = 1
        with self.assertRaises(ValueError):
            summarize([row, other])
        other["window"] = 0
        other["cache_s"] = 17
        with self.assertRaises(ValueError):
            summarize([row, other])

    def test_published_counts(self):
        path = Path(__file__).parent / "reports" / "visual_cache.json"
        report = json.loads(path.read_bytes())
        self.assertEqual(report["model"], "GLM-4.6V-Flash")
        self.assertEqual(len(report["comparisons"]), 3)
        for case in report["comparisons"]:
            self.assertEqual(case["requests"], 72)
        compact = report["comparisons"][-1]
        self.assertEqual(compact["all_four_equal"], 72)
        self.assertEqual(compact["flips"], 0)
        self.assertEqual(compact["cpu_mib"], 45.0)
        self.assertAlmostEqual(compact["cached_total_s"],
                               compact["hot_s"] + compact["layout_s"] + compact["build_s"], places=4)

    def test_seven_source_accounting(self):
        report = json.loads((Path(__file__).parent / "reports" / "visual_cache.json").read_bytes())
        audit = report["seven_source_audit"]
        self.assertEqual(len(audit["queries_per_video"]), audit["videos"])
        requests = audit["windows_per_video"] * sum(audit["queries_per_video"])
        self.assertEqual(requests, 432)
        self.assertEqual([c["mode"] for c in audit["comparisons"]],
                         [c["mode"] for c in report["comparisons"]])
        for case in audit["comparisons"]:
            self.assertEqual(case["requests"], requests)
            self.assertEqual(case["videos"], 7)
            self.assertAlmostEqual(case["cached_total_s"],
                                   case["hot_s"] + case["layout_s"] + case["build_s"], places=4)
        single, matched, compact = audit["comparisons"]
        self.assertEqual(single["flips"], 5)
        for case in (matched, compact):
            self.assertEqual((case["all_four_equal"], case["flips"]), (requests, 0))
        self.assertEqual(compact["cpu_mib"] * 2, matched["cpu_mib"])
        self.assertEqual(compact["faster_sources"], 7)
        self.assertEqual(round(100 * (1 - compact["cached_total_s"] / compact["normal_s"]), 1), 32.2)


if __name__ == "__main__":
    unittest.main()
