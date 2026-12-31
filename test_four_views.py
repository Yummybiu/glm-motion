from dataclasses import replace
from unittest import TestCase

import numpy as np

from four_views import Prior, search, seeds, geometry, question_ids, locate


class FourViewTests(TestCase):
    def setUp(self):
        x = np.array([[0,0,0,0],[0,0,0,0],[.9,0,0,0],[.8,0,0,0],[0,.7,0,0],[0,.6,0,0]])
        self.p = Prior(x, np.eye(6), np.eye(6), np.ones(6), tuple(range(6)))
        self.options = [(7,0,0,0), None, (2,1,1,2), (3,1,1,2), (0,8,2,1), (0,5,1,0)]

    def test_paid_branch(self):
        seen = []
        def read(i):
            seen.append(i)
            return self.options[i]
        a = search(self.p, ('A','B'), read)
        self.assertEqual(seen, [0,1,4,2])
        self.assertEqual(a['attempted'], seen)
        self.assertEqual(a['valid'], 3)
        self.assertEqual([a['answers'][k]['position'] for k in 'AB'], [0,4])
        self.assertTrue(all(v['issued'] for v in a['answers'].values()))
        self.assertEqual(a['visits'][2]['default'], 2)

    def test_pair_symmetry(self):
        p = self.p
        one = search(p, 'AB', self.options.__getitem__)
        other = search(p, 'BA', self.options.__getitem__)
        self.assertEqual(one, other)

    def test_delay_and_fixed(self):
        for strategy in ('fixed', 'delayed'):
            a = search(self.p, 'AB', self.options.__getitem__, feedback=strategy)
            self.assertEqual(a['attempted'], [0,1,2,3])
            self.assertFalse(a['answers']['B']['issued'])
            self.assertEqual(a['answers']['B']['reason'], 'tie')
            self.assertTrue(a['answers']['A']['issued'])

    def test_partial_and_absent(self):
        for k in range(1,5):
            out = search(self.p, 'B', lambda i: None, budget=k)
            self.assertEqual((out['used'],out['valid']), (k,0))
            self.assertEqual(out['answers']['B']['reason'], 'no_view')
        p = Prior(np.zeros((1,4)), np.ones((1,1)), np.ones((1,1)), np.ones(1), (0,))
        self.assertEqual(search(p, 'B',lambda j:(-1,2,3,-4))['used'],1)

    def test_no_access_on_bad_requests(self):
        def read(i):
            self.fail('unexpected image request')
        for c in ('AA','ABC','Z',''):
            with self.assertRaises(ValueError):
                search(self.p,c,read)
        for kw in [dict(feedback='bogus'),dict(budget=True),dict(budget=5),dict(minimum=float('nan'))]:
            with self.assertRaises(ValueError):
                search(self.p,'C',read,**kw)
        for p in (replace(self.p,tie=(0,)*6), replace(self.p,score=np.zeros((6,2))),
                  replace(self.p,initial=np.full(6,np.inf)),replace(self.p,local=np.full((6,6),2))):
            with self.assertRaises(ValueError):
                search(p,'D',read)
        with self.assertRaises(ValueError):
            search(self.p,'D',lambda i:[1,2,3])

    def test_tied_leader_or_wrong_relation(self):
        self.assertFalse(locate({3:[1,2,2,0]},'B')['issued'])
        self.assertFalse(locate({4:[0,0,0,0]},'D')['issued'])
        self.assertEqual(locate({4:[0,1,0,0]},'B',minimum=1)['reason'],'candidate')
        self.assertEqual(locate({4:[0,1,0,0]},'B',minimum=1.1)['reason'],'below_cutoff')
        self.assertFalse(locate({1:[0,0,0,8], 2:[0,0,0,8]},'D')['issued'])

    def test_named_goals(self):
        a='找出我放下哑铃后、再拿起来之前，手碰到耳朵或太阳穴的那次。'
        b='找出我放下哑铃后、再拿起来之前，手碰到嘴、下巴或下颌的那次。'
        self.assertEqual(question_ids([a,b]),('D','B'))
        for rows in ([a,a], [a.replace('耳朵或太阳穴','耳朵')], ['这次手碰过嘴、下巴或下颌吗？']):
            with self.assertRaises(ValueError):
                question_ids(rows)

    def test_cold_start(self):
        a=np.zeros((5,17,2))
        t=geometry(a,[a],range(5),unknown=[0])
        b=a.copy()
        b[0,4]=[100,200]
        u=geometry(b,[b],range(5),unknown=[0])
        for name in ('score','diverse','local','initial'):
            np.testing.assert_array_equal(getattr(t,name),getattr(u,name))
        self.assertNotIn(0, seeds(t,2))
        with self.assertRaises(ValueError):
            geometry(a,[],range(5))
        with self.assertRaises(ValueError):
            geometry(a,[a],range(5),unknown=[-1])
