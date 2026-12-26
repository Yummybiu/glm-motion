import unittest

from repeat_timing import compare, shifted, summarize


class RepeatTimingTests(unittest.TestCase):
    def test_at_boundary_and_minimum_frames(self):
        self.assertTrue(shifted(15, 20))
        self.assertTrue(shifted(25, 20))
        self.assertFalse(shifted(9, 12))
        self.assertFalse(shifted(16, 20))
        self.assertTrue(shifted(16, 20, 20))

    def test_starts_and_phases_disagree(self):
        bounds = [[0, 20], [20, 40], [40, 60], [60, 75], [75, 95]]
        rows = summarize([dict(id="a", intervals=bounds, anchors=[8, 28, 48, 68, 88])])
        self.assertEqual(rows["start_fast_or_slow_comparisons"], 1)
        self.assertEqual(rows["phase_fast_or_slow_comparisons"], 0)
        self.assertEqual(rows["phase_start_flag_in_common_comparisons"], 1)
        self.assertEqual(rows["phase_same_direction_files"], 0)

    def test_sustained(self):
        t = [0, 20, 40, 60, 75, 89, 104]
        bounds = list(zip(t, t[1:]))
        self.assertTrue(compare(bounds)[0]["persistent"])
        self.assertFalse(compare(bounds)[1]["has_next"])
        self.assertEqual(compare(bounds)[0]["i"], 4)
        self.assertFalse(compare(bounds, [2, 22, 42, 62, 76, 102])[0]["persistent"])

    def test_breaks_and_invalid_rows(self):
        bounds = [[i, i+20] for i in range(0, 100, 20)]
        self.assertFalse(compare(bounds, [1, 21, None, 61, 81]))
        self.assertFalse(compare(bounds[:-1] + [[90, 110]]))
        self.assertFalse(compare(bounds[:4]))
        with self.assertRaises(ValueError):
            compare(bounds, [20, 21, 42, 62, 86])
        with self.assertRaises(ValueError):
            summarize([dict(id="a", intervals=bounds)] * 2)
        with self.assertRaises(ValueError):
            compare([[2, 4], [1, 2]])


if __name__ == "__main__":
    unittest.main()
