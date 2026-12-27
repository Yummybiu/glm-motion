import unittest
from itertools import product, permutations
from interval_index import locate, paired_counts, reorder_effect, score_list, unordered_distance


class TestIntervalIndex(unittest.TestCase):
    def setUp(self):
        self.ids = ('u', 'v', 'w')
        self.gold = dict(zip(self.ids, 'abb'))

    def test_query_switch_includes_no_match(self):
        self.assertEqual(locate(self.ids, self.gold, 'b'), ('u', 'v'))
        self.assertEqual(locate(self.ids, self.gold, 'a'), ())
        self.assertEqual(locate(self.ids, self.gold, 'c'), ())
        self.assertEqual(locate(self.ids, dict.fromkeys(self.ids, 'b'), 'b'), ())

    def test_reorder_tracks_identity_and_absence(self):
        value = reorder_effect(self.ids, self.gold, self.gold, 'b')
        self.assertEqual(value, dict(kind='same_pair', changed=0, both=1))
        value = reorder_effect(self.ids, self.gold, self.gold, 'a')
        self.assertEqual(value, dict(kind='gain', changed=1, both=1))
        gold = dict(zip(self.ids, 'aab'))
        self.assertEqual(reorder_effect(self.ids, gold, gold, 'b')['kind'], 'lose')
        self.assertEqual(reorder_effect(self.ids, gold, gold, 'c')['kind'], 'absent')

    def test_first_pair_and_wrong_pair(self):
        pred = dict(zip(self.ids, 'aab'))
        self.assertEqual(score_list(self.ids, self.gold, pred, 'abc'),
                         dict(n=3, positive=1, negative=2, correct=2, hit=0, fp=0,
                              miss=0, wrong_pair=1, exact=0))
        o = score_list(self.ids, self.gold, dict.fromkeys(self.ids, 'a'), 'abc')
        self.assertEqual((o['miss'], o['hit'], o['fp']), (1, 0, 0))

    def test_distinct_actions_full_replay_is_a_classification_check(self):
        ref = dict(zip(self.ids, 'abc'))
        for vals in product('abcd', repeat=3):
            pred = dict(zip(self.ids, vals))
            results = [score_list(p, ref, pred, 'abc') for p in permutations(self.ids)]
            self.assertEqual(all(r['exact'] for r in results), pred == ref)
            self.assertEqual(sum(r['positive'] for r in results), 12)
            self.assertEqual(sum(r['negative'] for r in results), 6)
            for r in results:
                self.assertEqual(r['correct'] + r['miss'] + r['fp'] + r['wrong_pair'], 3)

    def test_unordered_requires_one_to_one(self):
        x = [[0], [1], [2]]
        for p in permutations(x):
            self.assertEqual(unordered_distance(x, p), 0)
        self.assertEqual(unordered_distance(x, [[0], [0], [2]]), 1)
        for bad in ([[1]] * 2, [[1, 2]] * 3, [[float('nan')]] * 3, [[]] * 3):
            with self.assertRaises(ValueError):
                unordered_distance(x, bad)

    def test_strict_pairing_and_missing_data(self):
        self.assertEqual(paired_counts(dict(a=1, b=1, c=0), dict(b=1, c=1, a=0)),
                         dict(n=3, wins=1, losses=1, both=1, neither=0))
        for other in ({}, {'x': 1}, {'a': 2}):
            with self.assertRaises(ValueError):
                paired_counts({'a': 1}, other)
        with self.assertRaises(KeyError):
            locate(self.ids, dict(u='a', v='b'), 'b')
        with self.assertRaises(ValueError):
            locate(('u', 'u', 'v'), self.gold, 'b')
        with self.assertRaises(ValueError):
            locate(self.ids, dict(u='a', v='b', w=None), 'b')
        with self.assertRaises(ValueError):
            score_list(self.ids, self.gold, self.gold, 'aa')


if __name__ == '__main__':
    unittest.main()
