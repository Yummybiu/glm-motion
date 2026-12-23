import unittest

from window_order import windows, search, controls, compare, covers, context, peak_window


def raw(y):
    return [[y, 0, -1], [0, -1, y], [-1, y, 0]]


class WindowOrderTests(unittest.TestCase):
    def test_grid_and_endpoints(self):
        self.assertEqual(windows(18), [[0, 3, 6, 9, 12, 15]])
        self.assertEqual(windows(19, True)[1], [3, 15, 12, 9, 6, 18])
        for a, b in zip(windows(103), windows(103, True)):
            self.assertEqual(a, sorted(b))
            self.assertEqual(a[::5], b[::5])
            self.assertEqual(a[1:5], b[4:0:-1])

    def test_winner_change_without_coverage_change(self):
        a = search(19, [raw(4), raw(3)])
        b = search(19, [raw(-1), raw(5)])
        out = compare(a, b, (7, 8))
        self.assertTrue(out["moved"] and out["normal"] and out["perturbed"])
        self.assertEqual((out["score_changes"], out["positive_changes"]), (2, 1))
        self.assertTrue(covers(a, (0, 15)))
        self.assertFalse(covers(b, (0, 15)))
        self.assertFalse(covers(a, (15, 16)))

    def test_reference_free_controls(self):
        states = [(0, 1, 0)] * 19
        states[0] = (2, 0, 0)
        out = controls(states)
        self.assertEqual(out["last"]["ties"], 2)
        self.assertEqual(out["ends"]["score"], 3)
        self.assertEqual(out["direction"]["score"], 3)
        self.assertEqual(search(19, [raw(1)] * 2)["frames"][0], 0)

    def test_order_offset_and_partial_overlap(self):
        # [0,15] touches only one endpoint. [3,18] to [15,30] cover both.
        a = search(34, [raw(99)] + [raw(2)] * 6)
        b = search(34, [raw(0)] * 7)
        self.assertEqual(context(a, b, (15, 16)), dict(inside=2, outside=2, contrast=0))
        self.assertIsNone(context(a, b, (15, 18)))

    def test_reject_bad_inputs(self):
        for n, x in [(15, []), (16, []), (16, [raw(1)[:2]]), (16, [raw(float("nan"))])]:
            with self.assertRaises(ValueError):
                search(n, x)
        with self.assertRaises(ValueError):
            compare(search(16, [raw(1)]), search(19, [raw(1)] * 2), (3, 4))
        with self.assertRaises(ValueError):
            covers(search(16, [raw(1)]), (4, 4))

    def test_matching_cv_samples_and_peak_ties(self):
        self.assertEqual(peak_window(21, [0, 1, 0, 3, 0, 0, 0])["frames"][0], 0)
        self.assertEqual(peak_window(21, [0, 0, 0, 2, 1, 0], True)["frames"][0], 3)
        self.assertIsNone(peak_window(16, [None] * 6))
        with self.assertRaises(ValueError):
            peak_window(16, [0] * 7)
