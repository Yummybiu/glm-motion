from dataclasses import replace
from unittest import TestCase

from look_tracks import coverage, anchor, checked, Archive
from test_look_forecast import sample, histories_data


class CoverageTests(TestCase):
    def setUp(self):
        r = self.r = sample()
        obj = self.a = Archive.__new__(Archive)
        obj.info = dict(clock=r.clock, source=r.source, pose=dict(pts_step=r.step, click=[.23,.56]))
        obj.rows = [dict(frame=s.frame-r.first, pts=s.pts) for s in r.rows]
        self.t, self.x = histories_data(r)
        self.doc = dict(pts=self.t, poses=self.x, reel=r.record()['checksum'], source='e'*64)

    def test_reuse_noncentral_click(self):
        self.assertEqual(anchor(self.r, self.a), (.23,.56))
        for bad in ([True,.56],[.2,1.1],[float('nan'),0.],None):
            self.a.info['pose']['click'] = bad
            with self.assertRaises(ValueError):
                anchor(self.r, self.a)

    def test_wrong_grid(self):
        for r in (replace(self.r, clock=29),replace(self.r, source='b'*64)):
            with self.assertRaises(ValueError):
                anchor(r, self.a)
        self.a.rows[1]['frame'] += 1
        with self.assertRaises(ValueError):
            anchor(self.r, self.a)

    def test_zero_throughput(self):
        poses = [None] * len(self.t)
        with self.assertRaisesRegex(ValueError,'no_tracks'):
            checked(self.r, dict(self.doc,poses=poses))
        poses[0] = self.x[0]
        with self.assertRaisesRegex(ValueError,'no_usable_history'):
            checked(self.r, dict(self.doc,poses=poses))

    def test_partial(self):
        poses = [p if t>60 else None for t,p in zip(self.t,self.x)]
        _, stats = checked(self.r, dict(self.doc,poses=poses))
        self.assertEqual(stats['unavailable'],[2])
        self.assertEqual(stats['status'],'partial')
        self.assertEqual(coverage(self.r,self.t,self.x)['status'],'covered')
        with self.assertRaises(ValueError):
            checked(self.r,dict(self.doc,reel='9'*64))
