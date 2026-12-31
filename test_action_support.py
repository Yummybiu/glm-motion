from dataclasses import replace
import itertools
from unittest import TestCase
from motion_events import Proposal, Reel, Sample, windows
from action_support import Support, supplement, transitions


def sample(text='+++-----+++', at=5, path='', time=None):
    if time is None:
        time = [i*100 for i in range(len(text))]
    r = Reel('session', 'train.mp4', '0'*64, '1'*64, 100, 1, 0, 0, 0,
             tuple(Sample(i*30, time[i], {'+':1, '-':-1, '?':0}[v], 1., 0.)
                   for i, v in enumerate(text)), tuple(v=='+' for v in path))
    (window,), _ = windows(r)
    return Proposal(r, window, at, 'head')


class TransitionSupport(TestCase):
    def test_examples(self):
        p = sample()
        for policy, target in [
            ('original', p.points), ('inner', (2,4,5,6,8)),
            ('outer', (1,3,5,7,9)), ('one', (1,4,5,6,9)),
            ('far', (1,5,5,5,9))
        ]:
            s = supplement(p, policy)
            self.assertEqual(s.points, target)
            self.assertIs(s.primary, p)
            self.assertEqual(s.as_dict()['original'], p.as_dict())
        x = supplement(p)
        self.assertEqual(x.additional, (1,4,6,9))
        self.assertEqual(x.as_dict()['corroborating']['action'], p.as_dict()['evidence']['action'])
        self.assertEqual(x.as_dict()['purpose'], 'transition_review_only')
        self.assertEqual(x.as_dict()['original']['duration_ticks'], [400,600])

    def test_contrast_ties_keep_identity(self):
        p = sample()
        flat = [0.]*11
        self.assertEqual(supplement(p, 'signal', signal=flat).points, p.points)
        flat[0], flat[4], flat[6], flat[9] = 4., -1., -3., 1.
        self.assertEqual(supplement(p, 'signal', signal=flat).points, (0,4,5,6,9))

    def test_bound_and_real_clock(self):
        p = sample(time=[0,2,75,171,493,514,559,575,659,778,889])
        self.assertEqual(supplement(p).points, (1,3,5,6,9))
        # 659 minus 559 is exactly one second, so it remains eligible.
        self.assertEqual(supplement(p, limit=1).points, (2,3,5,6,8))
        many = sample(time=[i*15 for i in range(11)])
        self.assertEqual(supplement(many, 'far', limit=1).points, (0,5,5,5,10))
        with self.assertRaises(ValueError):
            supplement(sample(time=[0,10,75,180,290,400,410,460,590,700,780]), limit=1)

    def test_gaps_and_blocked_sides(self):
        p = sample('++??---??++', 5)
        self.assertEqual(p.window.unknown_edges, (2,3,7,8))
        self.assertEqual(supplement(p).points, (0,4,5,6,10))
        self.assertEqual(supplement(p).as_dict()['original']['unknown_edge_frames'], [60,90,210,240])
        p = sample('+-+',1)
        self.assertEqual(supplement(p).additional, ())

    def test_no_passing_disputed_observations(self):
        p = sample('++-+---+-++', path='++-------++')
        self.assertEqual(p.window.disputed, (3,7))
        s = supplement(p, 'far')
        self.assertEqual(s.points, (0,2,5,8,10))
        self.assertEqual(s.as_dict()['original']['status'], 'review_grip_conflict')
        self.assertEqual([q['frame'] for q in s.as_dict()['original']['disputed_grips']], [90,210])
        q = replace(p, at=3)
        self.assertEqual(supplement(q, 'far').points, (0,2,3,8,10))

    def test_do_not_extend_across_unseen_or_inferred_positive(self):
        p = sample('+?+-----+?+', path='+++-----+++')
        self.assertEqual(supplement(p,'outer').points, p.points)
        p = sample('+++-----+++',path='--+-----+--')
        self.assertEqual(supplement(p,'outer').points, p.points)

    def test_action_and_role_integrity(self):
        p = sample()
        for fake in [(1,4,4,6,9), (0,5,5,7,8), (1,4,True,6,9),
                     (1,4,5,4,9), (1,4,5,6,20), (1,4,5,6,9.0), list(p.points)]:
            with self.assertRaises(ValueError):
                Support(p, fake)
        for v in (0,-1,None,1.,True,5):
            with self.assertRaises(ValueError):
                transitions(p,v)
        with self.assertRaises(ValueError):
            transitions(0)
        with self.assertRaises(ValueError):
            supplement(p, 'call')
        with self.assertRaises(ValueError):
            supplement(p, 'one', signal=[1]*11)
        for arr in ([], None, [0]*10, [False]*11, [float('inf')]*11, [float('nan')]*11):
            with self.assertRaises(ValueError):
                supplement(p, 'signal', signal=arr)

    def test_exact_enumeration(self):
        for start, n, end in itertools.product(range(1,5), range(1,8), range(1,5)):
            for at in range(start, start+n):
                p=sample('+'*start + '-'*n + '+'*end, at)
                for limit in range(1,5):
                    left, right = transitions(p,limit)
                    expected = {(a,b) for a in range(start) for b in range(start, at+1)
                                if b-a<=limit}
                    self.assertEqual(set(left),expected)
                    expected = {(d,c) for d in range(start+n,start+n+end)
                                for c in range(at,start+n) if d-c<=limit}
                    self.assertEqual(set(right),expected)
                    self.assertLessEqual(len(supplement(p,limit=limit).additional),4)
