import unittest
import numpy as np

from token_exchange import exchange, nearest_cells, summarize_exchange, ExchangeCounts


class ExchangeTests(unittest.TestCase):
    def test_cells(self):
        pts = [[1., 1.], [7., 7.]]
        np.testing.assert_equal(nearest_cells(pts, 8., 4, 2), [0, 15])
        np.testing.assert_equal(nearest_cells(pts[::-1], 8., 4, 2), [0, 15])
        for value in (0, 17, True):
            with self.assertRaises(ValueError):
                nearest_cells(pts, 8., 4, value)
        with self.assertRaises(ValueError):
            nearest_cells([[np.nan, 0.]], 8., 4, 1)

    def test_reversible(self):
        x = np.arange(80).reshape(4, 5, 4)
        before = x.copy()
        pos = [[0, 4], [1, 3]]
        y = exchange(x, pos)
        np.testing.assert_equal(x, before)
        np.testing.assert_equal(exchange(y, pos), x)
        for i in range(4):
            for j in range(5):
                source = i ^ 1 if j in pos[i // 2] else i
                np.testing.assert_equal(y[i, j], x[source, j])

    def test_bad_positions(self):
        x = np.zeros((4, 5, 8))
        for pos in ([[0], [5]], [[1, 1], [0, 1]], [[0]], [[-1], [0]], [[1.], [0.]]):
            with self.assertRaises(ValueError):
                exchange(x, pos)
        with self.assertRaises(ValueError):
            exchange(x[:3], [[0]])

    def test_counts_and_first_index_tie_break(self):
        a = np.eye(2)[[[0, 1], [1, 1], [0, 0], [0, 1]]]
        b = np.eye(2)[[[1, 0], [0, 1], [1, 1], [0, 0]]]
        b[3, 1] = 0.
        self.assertEqual(summarize_exchange(a, b, [0] * 4),
                         ExchangeCounts(2, 2, 1, 1, 1, 2, 1, 1))
        self.assertEqual(summarize_exchange(a, a, [0] * 4).repair, 0)
        for bad in ([0, 0, 0, 2], [0], [-1] * 4):
            with self.assertRaises(ValueError):
                summarize_exchange(a, b, bad)


if __name__ == "__main__":
    unittest.main()
