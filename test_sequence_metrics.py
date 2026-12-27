import json
from pathlib import Path
import unittest

from sequence_metrics import assess, first_match, paired, unrotate


class TestSequences(unittest.TestCase):
    def test_restore_rotations(self):
        for n in [2, 3, 6]:
            for answer in range(n):
                scores = [float(i == answer) for i in range(n)]
                orders = [scores[j:] + scores[:j] for j in range(n)]
                self.assertEqual(unrotate(orders), (answer, scores))

    def test_malformed_rotations(self):
        for bad in [[], [[0, 1]], [[1, 1], [2, float("nan")]]]:
            with self.assertRaises(ValueError):
                unrotate(bad)

    def test_first_and_inclusive_boundary(self):
        self.assertEqual(first_match([-95, -15, 90], 1), 0)
        self.assertEqual(first_match([-95, -16, -96], -1), 1)
        self.assertEqual(first_match([-95, -16, -95], 1), 2)
        with self.assertRaises(ValueError):
            first_match([1, 2, 3], 0)

    def test_all_three_required_for_no_match(self):
        r = assess([0, 10, 20], [0, 10, None], [1, 1, 0], -1, 2)
        self.assertEqual((r['answer'], r['joint'], r['strict']), (1, 0, 0))
        r = assess([0, 10, 20], [0, 10, 120], [1, 1, 1], 1, 2)
        self.assertEqual((r['answer'], r['joint']), (1, 0))

    def test_target_pair_and_strict_first_match(self):
        r = assess([10, 20, 120], [-100, 20, 120], [1, 1, 1], 1, 1)
        self.assertEqual((r['joint'], r['strict']), (1, 0))
        r = assess([10, 20, 120], [None, 20, 120], [0, 1, 1], 1, 1)
        self.assertEqual((r['joint'], r['strict']), (1, 0))

    def test_good_frame_bad_state(self):
        r = assess([0, 100, 99], [0, 75, 80], [1, 1, 1], 1, 0)
        self.assertEqual((r['localized'], r['answer'], r['supported'], r['joint']), (1, 1, 0, 0))

    def test_missing_is_not_a_negative(self):
        r = assess([0, 1, 2], [0, 1, 2], [1] * 3, 1, -1)
        self.assertEqual((r['answer'], r['false_positive']), (0, 0))

    def test_discordances(self):
        self.assertEqual(paired({'a': 1, 'b': 0, 'c': 1}, {'b': 1, 'c': 0}),
                         dict(n=2, left_only=1, right_only=0, wins=1, losses=1))

    def test_public_counts(self):
        artifact = Path(__file__).parent / 'reports' / 'sequence_pilot.json'
        for part in json.loads(artifact.read_text(encoding='utf8')).values():
            ref = next(r for r in part['scores'] if r['method'] == 'cv_coverage')
            for row in part['scores']:
                self.assertEqual(row['joint'] - ref['joint'], row['rescued'] - row['broken'])
                self.assertEqual(row['questions'], 36 * part['groups'])
                self.assertLessEqual(row['joint'], row['answer'])
                self.assertLessEqual(row['false_positive'], row['negatives'])
