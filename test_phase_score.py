from unittest import TestCase

from phase_score import Reference, grade, nearest, paired, pick


class PhaseTests(TestCase):
    def test_cyclic_order(self):
        self.assertEqual(pick([[0, 0, 1], [0, 1, 0], [1, 0, 0]]), (2, False))
        self.assertEqual(pick([[4, 1], [4, 1]]), (0, True))
        self.assertEqual(pick([[2, 3], [4, 0]]), (1, False))
        for bad in ([], [[1]], [[1, 2], [1]], [[1, 2], [0, float("nan")]]):
            with self.assertRaises(ValueError):
                pick(bad)

    def test_same_slot(self):
        for t in (47, 50, 44, 56):
            self.assertEqual(nearest([38, 50, 62], t), 1)
        self.assertEqual(nearest([38, 50, 62], 59), 2)
        with self.assertRaises(ValueError):
            nearest([38, 38, 62], 38)

    def test_right_answer_wrong_time(self):
        ref = Reference(31, 35, 39, 1)
        a = grade(ref, 40, 1, 1)
        self.assertEqual((a["answer"], a["local"], a["joint"]), (1, 1, 0))
        for t in (31, 35, 39):
            self.assertEqual(grade(ref, t, 1, 1)["joint"], 1)

    def test_guess_inside_interval(self):
        x = grade(Reference(40, 45, 53, 1), 42, 0, 1)
        self.assertEqual((x["time"], x["timed_answer"], x["support"], x["joint"]), (1, 1, 0, 0))

    def test_wrong_read_and_bad_label(self):
        ref = Reference(31, 35, 39, 1)
        a = grade(ref, 36, 1, 0)
        self.assertEqual((a["support"], a["local"], a["joint"]), (1, 0, 0))
        with self.assertRaises(ValueError):
            Reference(31, 38, 37, 0)
        with self.assertRaises(ValueError):
            grade(ref, 33, None, 1)

    def test_pair_by_key(self):
        a = {("a", 2, 0): 1, ("a", 2, 1): 0}
        b = {("a", 2, 1): 1, ("a", 2, 0): 0}
        self.assertEqual(paired(a, b), dict(n=2, wins=1, losses=1, delta=0))
        with self.assertRaises(ValueError):
            paired(a, {("a", 2, 1): 1})
