import unittest
import json
from pathlib import Path
from itertools import product
import numpy as np
from query_evidence import (QUERIES, ceiling, exact_sets, grounded_sets,
                            retrieve, select_reader)


class TestQueryEvidence(unittest.TestCase):
    def test_published_aggregate(self):
        path = Path(__file__).parent / 'reports' / 'query_evidence.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        n, empty = data['main_questions'], data['main_empty']
        self.assertEqual(n, len(QUERIES) * data['pairs_main'])
        self.assertEqual(data['control_questions'], len(QUERIES) * data['pairs_control'])
        for row in data['controls'] + data['generate']:
            correct_empty = row.get('correct_empty', row.get('empty_success'))
            self.assertEqual(row['n'], n)
            self.assertEqual(row['hit'], row['yes_hit'] + correct_empty)
            self.assertLessEqual(row['yes_hit'], n - empty)
            self.assertLessEqual(correct_empty + row['false_push'], empty)
            self.assertLessEqual(empty, correct_empty + row['false_push'] + row['tie'])
        for row in data['oracle']:
            self.assertLessEqual(row['shared'], row['adaptive'])
            self.assertEqual(row['adaptive'] - row['shared'], row['gap'])
            self.assertLessEqual(row['adaptive'], n)
        for row in data['timing']:
            self.assertLessEqual(row['all_ok'], row['hit'])
            self.assertLessEqual(row['hit'] + row['tie'] + row['false_push'], n)
        for row in data['swap']:
            self.assertLessEqual(row['drop'], row['n'])
            self.assertLessEqual(row['changed'] + row['tie'], row['n'])

    def test_reader_selection_uses_both_classes(self):
        self.assertEqual(select_reader([[-1, -2, 5], [-6, -4, -3]],
                                       [[20, 3, 6]]), (1, 2.0))
        self.assertEqual(select_reader([[2, 2]], [[3, 4]]), (0, -2.0))
        self.assertEqual(select_reader([[-1]], [[0]]), (0, 0.0))

    def test_reader_rejects_invalid_banks(self):
        for bad in ([], [[]], [[1, 2]], [[np.inf]], [[np.nan]], [0]):
            with self.assertRaises(ValueError):
                select_reader(bad, [[1]])
            with self.assertRaises(ValueError):
                select_reader([[1]], bad)

    def test_sets_all_pairs(self):
        for v in product([0, 1], repeat=4):
            x = np.array(v).reshape(2, 2)
            masks = [[(a is None or a == i) and (b is None or b == j)
                      for i, j in x] for a, b in QUERIES]
            np.testing.assert_array_equal(retrieve(x), masks)
            np.testing.assert_array_equal(retrieve(x[::-1]), np.array(masks)[:, ::-1])
            self.assertTrue(exact_sets(x, x).all())

    def test_extra_clip_and_empty(self):
        gold = [[0, 1], [1, 1]]
        wrong = [[0, 1], [0, 1]]
        self.assertEqual(exact_sets(wrong, gold).tolist(),
                         [False, False, True, True, True, False, True, False])

    def test_missing_value(self):
        gold = [[0, 1], [1, 1]]
        scores = exact_sets([gold, [[0, -1], [1, 1]]], gold)
        self.assertTrue(scores[0].all())
        self.assertEqual(scores[1].tolist(), [True, True] + [False] * 6)

    def test_correct_empty_for_wrong_reason(self):
        gold = [[0, 0], [1, 1]]
        faulty = [[1, 1], [1, 1]]
        self.assertTrue(exact_sets(faulty, gold)[5])
        self.assertFalse(grounded_sets(faulty, gold)[5])
        both = grounded_sets([gold, faulty], gold)
        self.assertTrue(both[0].all())
        self.assertFalse(both[1].any())

    def test_unqueried_attribute_not_required(self):
        gold = [[0, 1], [1, 1]]
        observed = [[0, 0], [1, 1]]
        self.assertEqual(grounded_sets(observed, gold).tolist(),
                         [True, True] + [False] * 6)

    def test_require_same_choice_for_rewrites(self):
        ok = np.array([[[1, 0], [1, 1], [0, 0]],
                       [[0, 1], [0, 0], [1, 1]]], bool)
        score = ceiling(ok)
        self.assertEqual((score.shared, score.conditional), (1, 2))
        self.assertEqual(score.shared_choices, (0, 1))
        self.assertEqual(score.missed_by_all, (0,))
        self.assertEqual(score.conflicts, ((1, 2),))

    def test_incompatible_triple(self):
        score = ceiling((~np.eye(3, dtype=bool))[:, :, None])
        self.assertEqual((score.shared, score.conditional), (2, 3))
        self.assertEqual(score.conflicts, ())

    def test_bad_input(self):
        for bad in (np.empty((0, 2), int), [[1, 2]], [[0.1, 1]], [1, 0]):
            with self.assertRaises(ValueError):
                retrieve(bad)
        for bad in (np.ones((2, 3, 4)), np.zeros((0, 2, 1), bool), [True]):
            with self.assertRaises(ValueError):
                ceiling(bad)
        with self.assertRaises(ValueError):
            exact_sets([[0, 0]], [[1, 1], [1, 0]])
        with self.assertRaises(ValueError):
            exact_sets([[0, -2]], [[1, 1]])
