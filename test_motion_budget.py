"""Small CPU-only fixtures. No media, GPU, external models or network."""
import unittest

import numpy as np

from dense_motion import history, forecasts, tracks
from motion_budget import motion_streams, matching_count, build_arms, nudge, reading_plan
from window_contract import make_slots, us


def example():
    ts = np.arange(25, dtype=np.int64)*40000
    boxes = np.tile([10, 10, 90, 110], (25, 1, 1)).astype(float)
    body = np.zeros((25, 1, 12, 3))
    body[..., 0] = np.arange(25)[:, None, None]+10
    body[..., 1] = np.arange(12)+25
    body[..., 2] = .8
    return ts, boxes, body, np.zeros(25)


def predict(xy, visible, offsets, horizon):
    # Constant translation plus an arbitrary position bias at both query times.
    return xy[-1]+8, xy[-1]+8+np.array([horizon/.04, 0.])


def collect(ts, boxes, body, changes, model=predict):
    return motion_streams(ts, [19, 23], boxes, body, changes, [180, 140], model)


class MotionTests(unittest.TestCase):
    def test_real_observations(self):
        ts = example()[0]
        np.testing.assert_array_equal(history(ts, 19), np.arange(16))
        self.assertIsNone(history(ts, 18))
        self.assertIsNone(history(ts*2, 23))
        x = history(np.rint(np.arange(40)*1e6/29.97).astype(int), 30)
        self.assertEqual((x[-1], len(set(x))), (25, 16))

    def test_constant_velocity_and_origin(self):
        out = collect(*example())
        for key in ('e2d', 'linear', 'accel'):
            np.testing.assert_allclose(out[key], 0, atol=1e-10)
        np.testing.assert_allclose(out['hold'], .04)
        np.testing.assert_allclose(out['pre_e2d'], .04)
        self.assertTrue(np.all(out['raw'] > .1))

    def test_nonuniform_acceleration(self):
        times = np.linspace(-.6, 0, 16)
        times[7], times[11] = -.327, -.158
        y = lambda t: 3*t*t + 2*t + 17
        x = np.tile(y(times)[:, None, None], (1, 12, 2))
        p = dict(xy=x, times=times, dt=.164, height=100)
        est = forecasts(p, x[-1], x[-1])
        np.testing.assert_allclose(est['accel'], y(.164))

    def test_missing_future_changes_only_retrospective_scores(self):
        args = example()
        ref = collect(*args)
        args[2][19:] = 0.
        got = collect(*args)
        self.assertEqual(got['seen'][0], 0.)
        self.assertEqual(got['past'][0], 1.)
        for key in ('pre_linear', 'pre_e2d', 'pre_accel', 'uncertain', 'arm'):
            self.assertEqual(got[key][0], ref[key][0])
        self.assertEqual(got['hold'][0], 0.)

    def test_lost_joints_are_masked_before_forecasting(self):
        args = example()
        args[2][:, :, 4, 2] = .15
        def predictor(xy, visible, offset, horizon):
            self.assertFalse(visible[:, 4].any())
            np.testing.assert_equal(xy[:, 4], 0.)
            self.assertEqual(offset[-1], 0.)
            self.assertEqual(len(offset), 16)
            return predict(xy, visible, offset, horizon)
        np.testing.assert_array_equal(collect(*args, predictor)['past'], 1.)

    def test_cut_and_incomplete_history(self):
        args = example()
        args[3][9] = 41
        np.testing.assert_equal(collect(*args)['past'], 0.)
        args = example()
        args[2][6, :, :9, 2] = .1
        np.testing.assert_equal(collect(*args)['seen'], 0.)

    def test_identity_ambiguity_breaks_track(self):
        ts, b, x, c = example()
        ids = tracks(ts, b.repeat(2, 1), x.repeat(2, 1), c, (180, 140))
        self.assertFalse(set(ids[0]) & set(ids[1]))

    def test_prediction_output_validation(self):
        for invalid in (np.zeros((12, 2)), np.full((2, 12, 2), np.nan)):
            with self.assertRaises(ValueError):
                collect(*example(), lambda *args: invalid)
        with self.assertRaises(ValueError):
            ts, b, x, c = example()
            motion_streams(ts, [19, 19], b, x, c, (180, 140), predict)

    def test_event_matching_is_one_to_one(self):
        self.assertEqual(matching_count([(0, 20)], [(0, 10), (10, 20)]), 1)
        self.assertEqual(matching_count([(0, 20), (0, 10)], [(0, 10), (10, 20)]), 2)
        self.assertEqual(matching_count([(0, 20), (1, 20)], [(0, 20)]), 1)


class WindowBudgetTests(unittest.TestCase):
    def setUp(self):
        self.files = list('abcd')
        self.anchors = dict.fromkeys(self.files, tuple((0, us(.75*2**i)) for i in range(8)))
        self.times = dict.fromkeys(self.files, list(range(0, us(120)+1, 250000)))
        self.sem = dict.fromkeys(self.files, [0.]*len(self.times['a']))

    def test_full_cross_and_request_dedup(self):
        arms = build_arms(self.files, self.times, self.anchors, self.sem, {'hold': self.sem})
        self.assertEqual(len(arms), 5)
        plan = reading_plan('action', self.files, self.times, self.anchors, arms)
        self.assertEqual(len(plan), 32)
        self.assertTrue(all(len(uses) == 5 for uses in plan.values()))

    def test_no_cherry_picking_or_partial_stream(self):
        with self.assertRaises(ValueError):
            build_arms(self.files, self.times, self.anchors, self.sem, {'hold': {'a': self.sem['a']}})
        with self.assertRaises(ValueError):
            build_arms(self.files, self.times, self.anchors, self.sem, {'hold': None})

    def test_symmetric_shift_only_eligible_short_windows(self):
        original = self.anchors['a']
        slots = make_slots(self.times['a'][-1], original)
        self.assertEqual(nudge(slots, original, 1), original)
        changed = nudge(slots, original, 1, original=True)
        self.assertEqual(changed[0], (250000, 1000000))
        self.assertEqual(nudge(slots, changed, -1), original)
        self.assertEqual(nudge(slots, original, -1, original=True), original)
        self.assertEqual(changed[1:], original[1:])


if __name__ == '__main__':
    unittest.main()
