import itertools
import unittest
import numpy as np

from evidence_transfer import margins, exchange, evidence_order


class TransferTests(unittest.TestCase):
    def test_semantic_mapping(self):
        logits = np.array([[[1, 4], [4, 1]], [[3, 1], [1, 3]]], dtype=np.uint8)
        np.testing.assert_array_equal(margins(logits, [1, 0]), [[3, 3], [-2, -2]])

    def test_letter_not_broadcast(self):
        with self.assertRaises(ValueError):
            margins([[1, 3], [0, 2]], [0])

    def test_shape_and_values(self):
        for x in ([], [[0, 0, 0]], [[0, np.inf]], [[0, np.nan]], [["A", "B"]]):
            with self.assertRaises(ValueError):
                margins(x, [0])

    def test_motion_without_flip(self):
        a = exchange([4, -2], [8, -5], [1, 0])
        self.assertEqual((a.count, a.toward, a.flips, a.correct_pairs), (2, 2, 0, 0))
        self.assertEqual(a.mean_shift, 3.5)

    def test_worse_and_ties(self):
        a = exchange([-2, 1, 0, -1], [1, -2, 3, 0], [1, 1, 1, 1])
        self.assertEqual((a.toward, a.flips, a.correct_pairs, a.inconclusive),
                         (3, 2, 1, 2))

    def test_reversing_class_names(self):
        z = np.array([1, 0, 1])
        x, y = np.array([-2, 1, 3]), np.array([2, -1, 0])
        self.assertEqual(exchange(x, y, z), exchange(-x, -y, 1-z))

    def test_label_shape(self):
        for target in ([0], [2, 1], [0., 1.], [[True, False]]):
            with self.assertRaises(ValueError):
                exchange([1, 2], [3, 4], target)

    def test_order_all_binary_inputs(self):
        for s in itertools.product((-1, 1), repeat=3):
            pairs = list(zip(s, s[1:]))
            expected = [s == (-1, 1, -1), (-1, 1) in pairs, (1, -1) in pairs]
            np.testing.assert_array_equal(evidence_order(s), np.where(expected, 1, -1))

    def test_unknown_is_not_a_negative(self):
        np.testing.assert_array_equal(evidence_order([[0, 1, -1], [-1, 1, -1]]),
                                      [[0, 0, 0], [1, 1, 1]])

    def test_bad_states(self):
        for s in ([0, 2, 1], [0, 1], [0, 1, np.nan]):
            with self.assertRaises(ValueError):
                evidence_order(s)
