import unittest
from unittest.mock import Mock

from query_verification import prioritize, verify


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.p = [[.8, .2], [.52, .48], [.3, .7], [.57, .43]]
        self.keys = ["x", "y", "z", "w"]

    def test_exclude_cached_and_account(self):
        order = prioritize(self.keys, self.p)
        self.assertEqual(order, (1, 3, 2, 0))
        read = Mock(return_value=[-10., 10.])
        answer = verify(self.p, order, {1: [0., 1.]}, read, 1)
        self.assertEqual(answer.requested, (3,))
        self.assertEqual(answer.reused, (1,))
        self.assertEqual(answer.labels, (0, 1, 1, 1))
        read.assert_called_once_with(3)
        baseline = verify(self.p, order, {1: [0., 1.]}, self.fail, 0, reuse=False)
        self.assertEqual(baseline.labels, (0, 0, 1, 0))

    def test_policies_and_bad_inputs(self):
        for mode in ("margin", "entropy", "disagreement", "switch", "value", "random", "distance"):
            order = prioritize(self.keys, self.p, method=mode,
                               triples=[[0, 1, 2], [1, 2, 3]], distances=[1, 3, 4, 7],
                               frame_p=[[row]*3 for row in self.p])
            self.assertEqual(sorted(order), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            verify(self.p, [0, 1, 2, 2], {}, self.fail, 1)
        with self.assertRaises(ValueError):
            verify(self.p, range(4), {4: [.2, .8]}, self.fail, 1)
        with self.assertRaises(ValueError):
            prioritize(self.keys, self.p, method="value", triples=[[0, 2, 2]])
