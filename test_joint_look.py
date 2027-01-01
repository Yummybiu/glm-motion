from dataclasses import replace
from unittest import TestCase

import numpy as np

from joint_look import Schedule, select


class JointLookTest(TestCase):
    def setUp(self):
        points = np.zeros((5, 2, 4))
        points[0,0,0], points[0,1,1] = .94,.94
        points[1,:,0] = .92
        points[2,:,1] = .85
        points[3,:,2] = .84
        self.s = Schedule(points,np.array([1.,.9,.8,.7,.6]),np.eye(5),np.eye(5),
                          np.arange(5),(2,2,2,7,7),tuple(range(5)))
        self.yes = lambda j,c: [2.,-1.]

    def test_visit_only_on_demand(self):
        visited = []
        checks = []
        def read(j):
            visited.append(j)
            return [0,5,0,0] if j==0 else [5,0,0,0]
        def check(j,c):
            self.assertIn(j,visited)
            checks.append((j,c))
            return self.yes(j,c)
        z = select(self.s,'AB',read,check,budget=2)
        self.assertEqual(visited,[0,1])
        self.assertEqual(z['attempted'],visited)
        self.assertEqual(checks,[(1,'A'),(0,'B')])
        self.assertEqual(z['answers']['B']['index'],0)
        self.assertEqual(z['answers']['A']['index'],1)
        self.assertEqual(z['answers']['A']['binary'],.5)

    def test_feedback_and_question_swap(self):
        def ask(c,**kw):
            return select(self.s,c,lambda i:[10,0,0,0],self.yes,budget=2,**kw)
        self.assertEqual(ask('AB')['attempted'],[0,2])
        self.assertEqual(ask('AB',feedback=False)['attempted'],[0,1])
        self.assertEqual(ask('A')['attempted'],[0,1])
        self.assertEqual(ask('C')['attempted'],[0,3])
        self.assertEqual(ask('BA')['attempted'],[0,2])
        self.assertEqual(ask('C',first_shared=False)['attempted'][0],3)

    def test_motion_beliefs_are_local(self):
        z = select(self.s,'AB',lambda i:[10,0,0,0],self.yes,budget=2)
        a,b = z['visits'][1]['weights']
        self.assertGreater(a,b)
        zz = select(self.s,'AB',lambda i:[10,0,0,0],self.yes,budget=2,learn=False)
        self.assertEqual(zz['visits'][1]['weights'],[.5,.5])
        zz = select(self.s,'C',lambda i:[10,0,0,0],self.yes,budget=2)
        self.assertEqual(zz['visits'][1]['weights'],[.5,.5])

    def test_rejected_leader_cannot_promote_another_candidate(self):
        for fallback in (False,True):
            for value,reason in (([-3,1],'rejected'),([1,-1],'rejected'),(None,'missing')):
                z = select(self.s,'A',lambda j:[5-j,0,0,0],
                           lambda j,c:value if j==0 else [1,1],fallback=fallback)
                self.assertEqual(z['binary_calls'],1)
                self.assertEqual(z['answers']['A']['reason'],reason)
                self.assertIsNone(z['answers']['A']['index'])

    def test_tied_leader_abstains(self):
        a = select(self.s,'A',lambda j:[3,0,0,0],self.yes,fallback=True)
        self.assertEqual(a['answers']['A']['reason'],'tie')
        self.assertEqual(a['binary_calls'],0)
        self.assertFalse(a['answers']['A']['alternative'])

    def test_four_checks_only_if_no_nomination(self):
        def check(j,c):
            return [2,3] if c=='B' else [0,-5]
        for fallback in (False,True):
            a = select(self.s,'AB',lambda j:[2,1,3,0],check,budget=1,fallback=fallback)
            self.assertEqual(a['answers']['B']['index'],0 if fallback else None)
            self.assertIsNone(a['answers']['A']['index'])
            self.assertEqual(a['binary_calls'],4*int(fallback))
        a = select(self.s,'B',lambda j:[2,1,3,0],lambda j,c:None if c=='D' else check(j,c),
                   budget=1,fallback=True)
        self.assertIsNone(a['answers']['B']['index'])
        for values in ([3,0,0,0],[3,-1,0,0]):
            a = select(self.s,'B',lambda j:values,check,budget=1,fallback=True)
            self.assertEqual(a['binary_calls'],0)

    def test_no_visibility_cannot_be_a_hit(self):
        def never(*args):
            self.fail('unexpected confirmation')
        a = select(self.s,'BC',lambda i:None,never,fallback=True)
        self.assertEqual(a['rank_calls'],4)
        self.assertEqual(len(set(a['attempted'])),4)
        self.assertEqual(a['binary_calls'],0)
        self.assertTrue(all(v['index'] is None for v in a['answers'].values()))

    def test_fewer_candidates_than_requests(self):
        p = np.zeros((1,17,2))
        s = Schedule.from_poses(p,p,[p],[1.5],[1],missing=(0,))
        self.assertEqual(s.expected.max(),0)
        result = select(s,'D',lambda i:[1,2,3,4],self.yes)
        self.assertEqual(result['attempted'],[0])

    def test_protect_array_and_time_boundaries(self):
        p = np.zeros((3,17,2))
        s = Schedule.from_poses(p,p,[p,p],[1,2,3],[0,1,1],missing=(1,))
        self.assertEqual(s.seed[1],0)
        self.assertEqual(s.affinity[0,1],0)
        with self.assertRaises(ValueError):
            s.seed[0] = 0
        for kwargs in (dict(tie=(0,0,2)),dict(seed=[0,2,0]),dict(episode=(0,1,0)),
                       dict(similar=np.tril(np.ones((3,3)))),dict(affinity=np.eye(2)),
                       dict(expected=np.zeros((3,0,4))),dict(seconds=[1,1,1]),
                       dict(expected=np.zeros((3,1,5))),dict(seed=np.ones(3)*np.nan)):
            with self.assertRaises(ValueError):
                replace(s,**kwargs)
        for args in (([],()),([p],[3]),([p],[True]),([p[:2]],())):
            with self.assertRaises(ValueError):
                Schedule.from_poses(p,p,args[0],[1,2,3],[0,0,0],missing=args[1])

    def test_input_validation(self):
        def never(*args):
            self.fail('unexpected observation')
        for c in ('AA','X','BCD',''):
            with self.assertRaises(ValueError):
                select(self.s,c,never,never)
        for kw in (dict(budget=True),dict(budget=0),dict(budget=5),dict(fallback=1),dict(learn=0)):
            with self.assertRaises(ValueError):
                select(self.s,'AB',never,never,**kw)
        for bad in ([True,0,0,0],[1,2,3],[float('nan'),0,0,0],[1.,2.,3.,float('inf')]):
            with self.assertRaises(ValueError):
                select(self.s,'A',lambda i:bad,never)
        with self.assertRaises(ValueError):
            select(self.s,'A',lambda i:[1,0,0,0],lambda i,c:[10],budget=1)
