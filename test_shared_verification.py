import unittest
from unittest.mock import Mock

from selective_index import Clip, utility
from shared_verification import build, common_groups, edge_law, lookup, select_shared, shared_gain


class SharedTests(unittest.TestCase):
    def setUp(self):
        self.votes = [(0, 0, 0), (1, 2, 1), (1, 2, 1)]
        self.clips = [Clip(k, 1, 3, (1, 2, 3), v) for k, v in zip("xyz", self.votes)]

    def test_tied_endpoints(self):
        groups = common_groups(self.votes, True)
        self.assertEqual(groups, ((0,), (1, 2)))
        self.assertEqual(edge_law([.5, .5, .5], groups), (.25, 0., .75))
        gains = shared_gain([.5, .5, .5], groups)
        self.assertEqual(gains[1], gains[2])
        self.assertEqual(shared_gain([.6, .3, .5], ((0,), (1,), (2,))), utility([.6, .3, .5]))

    def test_single_callback_all_targets(self):
        reader = Mock(return_value=(0., 0., 10.))
        idx = build(self.clips, reader, 3, gate=True, propagate=True)
        self.assertEqual([lookup(idx, t)["choice"] for t in range(3)], [2, 2, 0])
        self.assertEqual(idx["source"].count("indirect"), 1)
        reader.assert_called_once_with(self.clips[idx["selected"]].key, (1, 2, 3))

    def test_gate_and_bad_groups(self):
        self.assertIsNone(select_shared([(0, 0, 0)]*3, 3, gate=True)[0])
        for g in (((0,), (0,), (2,)), ((0,), (1, 2))):
            with self.assertRaises(ValueError):
                edge_law([.1, .2, .3], g)
        with self.assertRaises(ValueError):
            build(self.clips[:2], Mock())
        with self.assertRaises(ValueError):
            select_shared(self.votes, 3, target=3)
        with self.assertRaises(ValueError):
            select_shared(self.votes, 3, gate=True, policy=0)
