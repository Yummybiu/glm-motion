from unittest import TestCase
import numpy as np

from evidence_acquisition import acquire
from next_view import align, inspect, plan
from subject_anchor import solo, leading_gap
from target_revisit import proximity, affinity, opportunity, revisit


class ViewDecisionTests(TestCase):
    def setUp(self):
        self.x = np.array([[.4, .3], [.3, .4], [.9, .1], [.8, .2], [.1, .9], [.2, .8]])
        self.s = np.eye(6)
        self.focus = (0, 1)
        self.seed = (0, 1)

    def test_missing_and_both(self):
        self.assertEqual(align([('LRBN', [3,0,0,0], 0)]).direction, 1)
        self.assertEqual(align([('LRBN', [0,3,0,0], 1)]).direction, 0)
        self.assertEqual(align([('LRBN', [0,0,3,0], 2)]).direction, 2)
        self.assertEqual(align([('LRBN', [0,0,0,3], 3)]).direction, 2)
        self.assertEqual(align([('RBL', [3,0,0], 0)]).direction, 0)

    def test_letter_alignment(self):
        r = align([('LRBN', [4,1,2,3], 0), ('BNLR', [2,3,4,1], 2)])
        self.assertEqual((r.evidence, r.scores), ('L', (4.,1.,2.,3.)))

    def test_closed_option_sets(self):
        self.assertEqual(align([('LRB', [1,2,1], None)]).reason, 'invalid')
        self.assertEqual(align([('LRB', [2,2,1], 1)]).reason, 'tie')
        for x in [[], [('LLBR', [1,2,3,4], 3)], [('LRB', [1,2,3], 0)],
                  [('LRB',[1,2,float('nan')], 1)], [('LRB', [1,2,3], True)]]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                align(x)

    def test_actual_orders(self):
        for i, out in [(0, (0,1,2,3)), (1, (0,1,4,5))]:
            r = plan(self.x, self.s, self.focus, self.seed, [i,i])
            self.assertEqual(r.paid, out)
        r = plan(self.x, self.s, self.focus, self.seed, (0,1))
        self.assertEqual(r.paid, (0,1,2,4))

    def test_no_read_before_choice(self):
        log = []
        def read(i):
            self.assertNotIn(i, log)
            log.append(i)
            return i*2
        def ask(q, p):
            self.assertEqual(log, [0,1])
            self.assertEqual((q, p), ((0,1), (0,2)))
            return align([('RBL', [0,0,1], 2)])
        a, b, p = inspect(self.x, self.s, self.focus, self.seed, read, ask)
        self.assertEqual(a.paid, tuple(log))
        self.assertEqual(p, (0,2,8,10))
        self.assertEqual(b.evidence, 'L')

    def test_reject_invalid_request_before_read(self):
        for k, s in [((0,0), (0,1)), ((0,1), (1,1)), ((0,2), (0,1)), ((0,1),(3,-1))]:
            with self.subTest(k=k, s=s), self.assertRaises(ValueError):
                inspect(self.x, self.s, k, s, lambda i: self.fail('unexpected read'), align)

    def test_redundancy_and_reproducibility(self):
        x = self.x.copy()
        s = self.s.copy()
        s[2,0] = 1.
        c = plan(x, s, self.focus, self.seed, (0,0))
        self.assertEqual(c.paid[-2], 3)
        np.testing.assert_array_equal(x, self.x)
        for t in ([-1]*6, [0,1], [1,1,2,3,4,5], [True,0,2,3,4,5]):
            with self.assertRaises(ValueError):
                plan(x, s, self.focus, self.seed, (0,0), tie=t)

    def test_residual_effect_on_single_target(self):
        x = self.x.copy()
        s = self.s.copy()
        link = np.zeros_like(s)
        link[2,0] = 1
        args = (x, s, link, (0,), (0,), 2, lambda i: (0.,0.))
        self.assertEqual(revisit(*args, mode='local').paid, (0,3))
        self.assertEqual(revisit(*args, mode='global').paid, (0,2))
        self.assertEqual(revisit(*args).observations[-1].default, 2)

    def test_single_scalar_cannot_reorder(self):
        def run(v):
            return acquire(self.x, self.s, (1,), self.seed, 4, lambda i: (0,v)).paid
        self.assertEqual(run(0.), run(.98))
        self.assertEqual(run(0.), (0,1,4,5))

    def test_prediction_union(self):
        x = np.array([[[0.,1.],[2.,0.]]])
        np.testing.assert_allclose(opportunity(x), [[1.,1.]])
        self.assertTrue((opportunity(x, mix='mean') < .75).all())
        with self.assertRaises(ValueError):
            opportunity(x-1)

    def test_invalid_budget(self):
        for bad in [True,0,-1,7,1]:
            with self.subTest(n=bad), self.assertRaises(ValueError):
                acquire(self.x, self.s, (0,1), (0,1), bad, self.fail)
            with self.subTest(n=bad), self.assertRaises(ValueError):
                revisit(self.x, self.s, self.s, (0,1), (0,1), bad, self.fail)
        with self.assertRaises(ValueError):
            revisit(self.x, self.s, self.s, (0,1), (0,1), 2, lambda i: (float('nan'), 0.))

    def test_translation_scale_side_and_time(self):
        p = np.random.default_rng(42).normal(100,50,(5,17,2))
        p[:,11:13] = p[:,5:7]+[0,100]
        d, side, desc = proximity(p)
        d2, side2, desc2 = proximity(2*p + 30)
        np.testing.assert_allclose(d, d2)
        np.testing.assert_array_equal(side, side2)
        np.testing.assert_allclose(desc, desc2)
        s, link = affinity([0,1,0], np.zeros((3,4)), (0.,1.,8.))
        self.assertEqual(link[0,1], 0.)
        self.assertGreater(s[0,1], 0.)
        self.assertLess(link[0,2], .15)
        with self.assertRaises(ValueError):
            affinity(side, desc, [0]*5)


class SoloTests(TestCase):
    def test_clipped_center(self):
        self.assertEqual(solo([[-20,10,20,30],[1,1,9,10]], 100,100), (.1,.2))
        self.assertEqual(leading_gap([{'hands':{}},{'hands':{'0':{}}}]), 1)
        self.assertEqual(leading_gap([{'hands':{}}]), 1)

    def test_refuse_absence_or_ambiguity(self):
        for boxes in ([], [[0,0,5,80]], [[0,0,20,20],[0,30,20,80]], [[0,0,20,np.nan]]):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                solo(boxes, 100, 100)
