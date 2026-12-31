import unittest

import numpy as np
from solo_return import ReturnTrack, needs_review


class TestReturns(unittest.TestCase):
    def setUp(self):
        self.home = np.array([4., 7., 27., 64.])
        self.away = np.array([99., 7., 172., 46.])
        self.track = ReturnTrack((15, 20), known_solo=True)

    def test_interior_and_leading_are_different(self):
        hole = {'hands': {}}
        hand = {'hands': {'1': {}}}
        self.assertFalse(needs_review([hole] * 19))
        self.assertFalse(needs_review([hole] * 19 + [hand] + [hole] * 9))
        self.assertFalse(needs_review([hand] + [hole, hand] * 15))
        self.assertTrue(needs_review([hand] + [hole] * 10))
        with self.assertRaises(ValueError):
            needs_review([hole], limit=True)

    def test_cannot_infer_identity_from_a_gap_before_initial_click(self):
        for _ in range(12):
            self.assertIsNone(self.track.step([self.away]).box)
        self.assertEqual(self.track.step([self.home]).state, 'start')

    def test_short_gap_and_contiguous_reappearance(self):
        self.track.step([self.home])
        self.assertIsNone(self.track.step([]).box)
        self.assertEqual(self.track.step([self.home]).state, 'follow')
        for _ in range(3):
            self.assertIsNone(self.track.step([]).box)
        self.assertEqual(self.track.step([self.away]).state, 'pending')
        self.assertEqual(self.track.step([self.away]).state, 'return')
        self.assertEqual(self.track.step([self.away]).state, 'follow')

    def test_changing_position_can_trigger_loss_without_a_blank(self):
        self.track.step([self.home])
        result = [self.track.step([self.away]).state for _ in range(4)]
        self.assertEqual(result, ['missing', 'missing', 'pending', 'return'])

    def test_no_return_to_wrong_or_ambiguous_box(self):
        self.track.step([self.home])
        for _ in range(3):
            self.track.step([])
        self.assertEqual(self.track.step([self.home]).state, 'pending')
        self.assertEqual(self.track.step([self.away]).state, 'pending')
        self.assertEqual(self.track.step([self.home, self.away]).state, 'ambiguous')
        self.assertEqual(self.track.step([self.away]).state, 'pending')
        self.assertEqual(self.track.step([]).state, 'missing')
        self.assertEqual(self.track.step([self.away]).state, 'pending')
        decision = self.track.step([self.away])
        self.assertEqual(decision.box, tuple(self.away))
        self.assertEqual(decision.state, 'return')

    def test_invalid_inputs(self):
        for mode in [False, 1, None]:
            with self.assertRaises(ValueError):
                ReturnTrack([0, 0], known_solo=mode)
        for click in [[0, -1], [1], [2, np.inf]]:
            with self.assertRaises(ValueError):
                ReturnTrack(click, known_solo=True)
        for bad in [[[0, 1, 1, 55]], [[0, 1, 77, np.nan]], [self.home[:3]]]:
            with self.assertRaises(ValueError):
                self.track.step(bad)


if __name__ == '__main__':
    unittest.main()
