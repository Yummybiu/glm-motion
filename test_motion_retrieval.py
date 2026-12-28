import json
import unittest

import numpy as np

from motion_retrieval import Segment, build_index, locate, replay


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.parts = [Segment(f"s{i}", str(i//2), (10*i, 10*i+9),
                              (10*i, 10*i+4, 10*i+8)) for i in range(22)]
        self.x = np.random.default_rng(8).normal(size=(22, 3, 12, 2))
        self.sessions = {c.key: c.session for c in self.parts}
        self.used = []

    def build(self, mode="fixed"):
        self.used.clear()
        def read(key, frames, offset):
            self.assertNotIn(key, [k for k, _ in self.used])
            self.assertNotIn(self.sessions[key], ("9", "10"))
            self.used.append((key, offset))
            return np.roll([.1, 2., .1], -offset)
        s = build_index(self.parts, self.x, {str(j) for j in range(9)},
                        ["a", "b", "c"], read, 12, model="demo", revision="v1",
                        scheme="three frames", calibration=mode)
        return json.loads(json.dumps(s))

    def test_full_replay_and_no_leakage(self):
        for policy in ("fixed", "mean", "median", "raw", "position"):
            snapshot = self.build(policy)
            self.assertEqual(len(self.used), 12)
            idx = replay(snapshot, self.sessions)
            result = locate(idx, ("s18", "s19", "s21"), 1)
            self.assertEqual(result["choice"], 2)
            self.assertFalse(result["segments"])
            self.assertEqual([r["label"] for r in result["evidence"]], [1]*3)
            for k, (_, _, refs, _) in idx.items():
                self.assertTrue(all(self.sessions[k] != self.sessions[a] for r in refs for a in r))
            first = self.used.copy()
            self.x[18:] *= -10.
            self.build(policy)
            self.assertEqual(self.used, first)

    def test_no_silent_corruption(self):
        for field in ("offset", "label", "source", "frames"):
            snapshot = self.build("median")
            row = snapshot["records"][0]
            if field == "offset":
                s = snapshot["supports"][0]
                s["offset"] = (s["offset"]+1) % 3
            elif field == "label":
                row["label"] = 0
            elif field == "source":
                row["refs"][0][0] = row["key"]
            else:
                snapshot["supports"][0]["frames"][0] = -1
            with self.assertRaises(ValueError):
                replay(snapshot, self.sessions)

    def test_actual_source_intervals(self):
        idx = dict(replay(self.build(), self.sessions))
        seg, _, refs, _ = idx["s0"]
        idx["s0"] = seg, 0, refs, (.8, .1, .1)
        self.assertEqual(locate(idx, ("s0", "s3", "s1"), 1)["segments"],
                         (("s0", 0, 9), ("s3", 30, 39)))
        with self.assertRaises(KeyError):
            locate(idx, ("s0", "s1", "missing"), 0)
        with self.assertRaises(ValueError):
            locate(idx, ("s0", "s1", "s0"), 0)
        with self.assertRaises(ValueError):
            locate(idx, ("s0", "s1", "s2"), 3)

    def test_invalid_input_before_glm(self):
        self.parts[0] = Segment("bad", "0", (0, 6), (0, 6, 7))
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.used)
