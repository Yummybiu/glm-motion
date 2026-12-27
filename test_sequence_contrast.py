import json
from pathlib import Path
import unittest

from sequence_contrast import direction_audit, no_match_margin


def rotate(scores):
    return [scores[i:] + scores[:i] for i in range(3)]


class TestDirectionAudit(unittest.TestCase):
    def test_no_match_score_without_selecting_no_match(self):
        high = rotate([7, 3, 6])
        low = rotate([7, 3, -5])
        result = direction_audit([([0, 80, 80], low, high)])
        self.assertEqual((result['selected_none'], result['false_positives']), (0, 1))
        self.assertEqual((result['wins'], result['answer_changes']), (1, 0))
        self.assertIsNone(result['balanced'])

    def test_only_one_direction_has_no_match(self):
        x, y = rotate([2, 1, 0]), rotate([2, 1, 3])
        rows = [([0, 80, 80], x, y), ([100, 10, 0], y, x),
                ([100, 100, 100], y, y), ([100, 0, 200], x, x)]
        result = direction_audit(rows)
        self.assertEqual(result['comparable'], 2)
        self.assertEqual(result['negatives'], 4)
        self.assertEqual(result['both_correct'], 3)
        self.assertEqual(result['balanced'], 1)

    def test_fixed_direction_bias(self):
        x, y = rotate([2, 1, 0]), rotate([2, 1, 1])
        z = direction_audit([([0, 80, 90], x, y)] * 5 + [([90, 10, 10], x, y)])
        self.assertEqual((z['wins'], z['losses'], z['balanced']), (5, 1, .5))

    def test_tie_despite_different_logit_levels(self):
        u = [[2, 0, 1], [0, 0, 0], [0, 0, 0]]
        v = [[3, 0, 2], [0, 0, 0], [0, 0, 0]]
        self.assertEqual(no_match_margin(u), no_match_margin(v))
        self.assertEqual(direction_audit([([80, 0, 0], u, v)])['ties'], 1)

    def test_reject_partial_or_nonfinite(self):
        for bad in [[], [[0, 1], [1, 0]], [[0, 0, float("inf")]] * 3]:
            with self.assertRaises(ValueError):
                no_match_margin(bad)
        with self.assertRaises(ValueError):
            direction_audit([([0, None, 1], rotate([0, 1, 2]), rotate([0, 1, 2]))])

    def test_counts_and_contrasts(self):
        file = Path(__file__).parent / 'reports' / 'sequence_contrast.json'
        result = json.loads(file.read_bytes())
        for group in result['timing'].values():
            by_method = group['by_method']
            for row in by_method.values():
                self.assertEqual(row['joint'], row['correct_negative'] + row['correct_positive'])
                self.assertLessEqual(row['fp'] + row['correct_negative'], group['negative'])
                self.assertLessEqual(row['strict'], row['joint'])
                self.assertLessEqual(row['joint'], row['answer'])
            for c in group['comparisons']:
                a, b = by_method[c['candidate']], by_method[c['baseline']]
                self.assertEqual(c['win'] - c['loss'], a['joint'] - b['joint'])
                self.assertEqual(c['negative_delta'] + c['positive_delta'], a['joint'] - b['joint'])
                self.assertEqual(c['fp_delta'], a['fp'] - b['fp'])
        for block in result['matched'].values():
            for row in block['audit'].values():
                self.assertEqual(row['wins'] + row['losses'] + row['ties'], row['comparable'])
                self.assertEqual(row['up_no_match'] + row['down_no_match'], row['comparable'])
                self.assertAlmostEqual(row['balanced'], (row['up_rate'] + row['down_rate']) / 2, places=5)
            for name in ('coverage', 'pixels', 'numbers'):
                a, b = block['audit'][name + '_center'], block['results']['glm_' + name]
                self.assertEqual(a['false_positives'], b['false_positive'])
                self.assertEqual(a['negatives'], b['negative'])
        for choices in result['known_interval_classification'].values():
            for c in choices:
                self.assertEqual(c['win'] - c['loss'], c['uniform'] - c['control'])
