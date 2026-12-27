import json
import unittest
from pathlib import Path

from joint_evidence import Decision, audit, compare_prefixes, nominations, shared_times
from joint_evidence import centered_times, motion_features, retrieve, need_distinct_slots
from joint_evidence import relation_ceiling


class JointEvidence(unittest.TestCase):
    def test_report_from_anonymous_histogram(self):
        src = Path(__file__).parent / 'reports' / 'joint_outcomes.json'
        records = json.loads(src.read_text(encoding='utf-8'))
        expected = {
            'fixed': {'glm': (8, 258, 258, 0), 'geometry': (13, 302, 302, 0),
                      'support': (14, 316, 316, 0)},
            'fine': {'glm': (91, 322, 328, 6), 'geometry': (85, 370, 376, 6),
                     'support': (84, 387, 392, 5)},
        }
        self.assertEqual(set(records), {'fixed', 'fine', 'adaptive'})
        for grid, metrics in records.items():
            self.assertEqual(set(metrics), {'glm', 'geometry', 'support'})
            for name, counts in metrics.items():
                data = []
                for key, freq in counts.items():
                    self.assertRegex(key, r'^[01]{3}/[01]{3}/[01]{3}$')
                    self.assertIs(type(freq), int)
                    self.assertGreater(freq, 0)
                    data.extend([tuple(tuple(map(int, r)) for r in key.split('/'))] * freq)
                self.assertEqual(len(data), 165)
                result = relation_ceiling(data)
                if grid in expected:
                    keys = ('decisive', 'per_repetition', 'per_query', 'need_switch')
                    self.assertEqual(tuple(result[k] for k in keys), expected[grid][name])

    def test_times(self):
        self.assertEqual(shared_times([(6, 8, 10), (8, 10, 12)]), (10, 11, 12))
        self.assertEqual(shared_times([(14, 21, 32), (16, 25, 36)]), (15, 23, 34))
        self.assertEqual(nominations((15, 23, 35), (19, 29, 35)), (1, 1, 2))

    def test_no_decision(self):
        d = Decision((0, 0, 0), 2)
        flags = audit(d, 1, (0, 1, 0))
        self.assertEqual(flags["disagree"], 0)
        self.assertEqual(flags["reachable"], 0)
        self.assertEqual(flags["candidate_ceiling"], 1)
        self.assertEqual(flags["loss"], 1)

    def test_slot_change_without_value(self):
        d = Decision((0, 1, 1), 0)
        self.assertEqual(d.substitute(2).selected, 1)
        flags = audit(d, 1, (1, 1, 0))
        self.assertEqual((flags["disagree"], flags["decisive"]), (1, 0))

    def test_outcome_depends_on_relation(self):
        d = Decision((0, 2, 0), 2)
        self.assertEqual(audit(d, 1, (0, 0, 1))["missed"], 1)
        flags = audit(d.substitute(1), 1, (0, 0, 1))
        self.assertEqual((flags["decisive"], flags["win"]), (1, 1))

    def test_trajectory(self):
        self.assertEqual(compare_prefixes(0, .05, 0, .10), (True, True))
        self.assertEqual(compare_prefixes(0, .06, 0, .09), (False, False))

    def test_validation(self):
        with self.assertRaises(ValueError):
            Decision([1, 0, 3], 1)
        with self.assertRaises(ValueError):
            shared_times([(13, 16, 12)])
        with self.assertRaises(ValueError):
            nominations((1, 2, 3), (4, 5, float("nan")))
        with self.assertRaises(ValueError):
            audit(Decision((1, 0, 1), 2), -1, (0, 1, 0))
        with self.assertRaises(ValueError):
            audit(Decision((1, 0, 1), 2), 0, (0, 1, 2))

    def test_centered(self):
        self.assertEqual(centered_times([7, 13, 22]), (10, 14, 18))
        self.assertEqual(centered_times([21, 23]), (18, 22, 26))
        with self.assertRaises(ValueError):
            centered_times([1], step=0)

    def test_dual_requirement(self):
        self.assertIsNone(need_distinct_slots((0, 0, 0), (1, 0, 0)))
        self.assertTrue(need_distinct_slots((1, 0, 0), (0, 1, 1)))
        self.assertFalse(need_distinct_slots((1, 1, 0), (0, 1, 0)))

    def test_dependent_choices_can_be_unnecessary(self):
        a = [(1, 0, 0), (1, 1, 0), (0, 0, 0)]
        b = [(0, 1, 0), (0, 1, 0), (0, 1, 1)]
        out = relation_ceiling([a, b])
        self.assertEqual(out['per_query'], 5)
        self.assertEqual(out['per_repetition'], 5)
        self.assertEqual(out['single'], 4)
        self.assertEqual(out['need_switch'], 0)
        self.assertEqual(out['decisive'], 5)

    def test_need_switch(self):
        matrix = [(1, 0, 1), (0, 1, 0), (0, 1, 0)]
        out = relation_ceiling([matrix])
        self.assertEqual(out['per_repetition'], 2)
        self.assertEqual(out['per_question'], 3)
        self.assertEqual(out['need_for_all_three'], 1)
        self.assertEqual(out['need_switch'], 1)
        with self.assertRaises(ValueError):
            relation_ceiling([matrix[:2]])
        with self.assertRaises(ValueError):
            relation_ceiling([])

    def test_relation_retrieval(self):
        def action(leg, arm, offset=0):
            rows = [(s, s+20, s+40-t*arm, s+50+t*leg, s+80, s+100)
                    for t, s in enumerate([offset]*4)]
            return motion_features(rows, 50)
        q = action(1, 2)
        self.assertEqual(q, action(1, 2, offset=100))
        past = [action(1, 0), action(0, 2), action(3, 2)]
        times = [15, 30, 20]
        est = retrieve(q, past, times)
        self.assertEqual((est['lower'], est['upper']), (15, 30))
        self.assertEqual(set(retrieve(q, past, times, neighbors=3).values()), {20})
        with self.assertRaises(ValueError):
            retrieve(q, past, times, neighbors=4)
        with self.assertRaises(ValueError):
            motion_features([(1, 2, 3, 4, 5, 6)]*3, 1)
