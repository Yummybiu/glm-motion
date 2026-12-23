import unittest

from event_controls import ORDERS, question, read, summed_margins, scores, calibrate, compare


class EventControlTests(unittest.TestCase):
    def test_budget_and_prompts(self):
        for name, groups in ORDERS.items():
            indices = [i for group in groups for i in group]
            self.assertEqual(sorted(indices), [5] * 6 if name == "lastcopy" else list(range(6)))
            self.assertEqual(len(question(name)), 3)
        for fwd, back in (("parts", "swap"), ("split", "split_back")):
            self.assertEqual(ORDERS[back], tuple((b, a) for a, b in ORDERS[fwd]))
            self.assertEqual(question(fwd), question(back))
        self.assertEqual(question("lastcopy"), question("witness"))
        self.assertEqual(ORDERS["middle"][0][::5], (0, 5))

    def test_rotations_and_unknown(self):
        m = [[2, 0, 4], [0, 4, 2], [4, 2, 0]]
        self.assertEqual(read("witness", [m]), (-2,))
        self.assertEqual(read("split", [m, m, m]), (-2, -2, -2))
        with self.assertRaises(ValueError):
            read("split", [m])

    def test_difference_of_maxima_is_not_maximum_of_differences(self):
        out = scores({"split": [7, 2, 0], "split_back": [5, 8, 0]})
        self.assertEqual(out["split_diff"], -1)
        self.assertEqual(out["split_peakdiff"], 2)
        self.assertEqual(out["split_mean"], 7.5)
        with self.assertRaises(ValueError):
            scores({"parts": [1]})
        with self.assertRaises(ValueError):
            scores({"lastcopy": [float("nan")]})

    def test_calibration_tie_at_three_times_scale(self):
        def rotated(top, runner):
            return [[top, runner, 0], [runner, 0, top], [0, top + 1, runner]]

        one, two = rotated(27, 21), rotated(29, 23)
        a = summed_margins("split", [one] * 3)
        b = summed_margins("split_back", [two] * 3)
        self.assertEqual(a, (19, 19, 19))
        self.assertEqual(scores({"split": a, "split_back": b})["split_diff"], 0)
        self.assertAlmostEqual(read("witness", [one])[0], a[0] / 3)

    def test_calibration_and_pairing(self):
        self.assertEqual(calibrate(list(range(46))), 3)
        self.assertEqual(calibrate([1, 1, 2], keep=2), 1)
        base, new = {"x": 0, "y": -1}, {"y": 1, "x": -2}
        self.assertEqual(compare(base, new, 0),
                         dict(n=2, base=1, target=1, gain=1, loss=1, stronger=1))
        self.assertEqual(compare(base, new, -1, 2)["loss"], 2)
        with self.assertRaises(ValueError):
            compare(base, {"x": 1}, 0)
        with self.assertRaises(ValueError):
            calibrate([2], keep=2)
