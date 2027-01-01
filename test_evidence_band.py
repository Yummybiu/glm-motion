import itertools
from math import exp
import unittest

import numpy as np

from contrast_visit import Proposal, Vote
from evidence_band import Check, support, interval_mass, arrange, endpoints, search, decide


def points(n):
    return [Proposal(str(i),i,i/n,(n-i)/n,.5)for i in range(n)]


class EvidenceBand(unittest.TestCase):
    def test_brute(self):
        rng=np.random.default_rng(328)
        for n in range(1,14):
            keys=list(map(str,range(n)))
            for _ in range(12):
                rng.shuffle(keys)
                val=rng.uniform(-4,4,(n,3))
                val[rng.uniform(size=n)>.6]=0
                expected=np.zeros(n)
                all_weight=0.
                for a,b in itertools.combinations_with_replacement(range(n+1),2):
                    weight=exp(sum(row[0 if i<a else 1 if i<b else 2]for i,row in enumerate(val)))
                    expected[a:b]+=weight
                    all_weight+=weight
                actual=interval_mass(keys,dict(zip(keys,val)))
                self.assertEqual(list(actual),keys)
                np.testing.assert_allclose(list(actual.values()),expected/all_weight,atol=1.e-12)

    def test_empty_state_allowed(self):
        self.assertAlmostEqual(interval_mass(['only'],{})['only'],1/3)
        p=interval_mass(['a','b','c'],{})
        self.assertAlmostEqual(p['a'],p['c'])
        self.assertLess(p['a'],p['b'])

    def test_large_values(self):
        keys=list(map(str,range(32)))
        a=interval_mass(keys,dict.fromkeys(keys,(4.,-4.,-4.)))
        self.assertTrue(all(0.<=v<=1. for v in a.values()))
        self.assertLess(a[keys[0]],a[keys[-1]])

    def test_incomplete(self):
        for v in (Vote(None,None),Vote(None,3),Vote(1,None)):
            self.assertEqual(support(v),(0.,0.,0.))
        self.assertEqual(support(Vote(5.,-1.)),(-4.,2.,-2.))
        self.assertEqual(support(Vote(2.,2.),'reverse'),(4.,-4.,-4.))
        self.assertEqual(support(Vote(3.,.1),'fixed'),(0.,0.,0.))
        with self.assertRaises(ValueError):support(Vote(None,None),'unknown')

    def test_invalid_queries(self):
        for k,r in (([],{}),(['a','a'],{}),(['b'],{'a':(1,2,3)}),([' '],{}),
                    (['a'],{'a':(1,2)}),(['a'],{'a':(1,float('nan'),2)}),
                    (['a'],{'a':(0,0,5)})):
            with self.assertRaises(ValueError):interval_mass(k,r)
        with self.assertRaises(ValueError):endpoints(points(1))
        with self.assertRaises(ValueError):arrange([points(2),points(3)],'visible','contact')
        with self.assertRaises(ValueError):arrange([points(3)],'contact','hold')
        with self.assertRaises(ValueError):arrange([points(3)],'hold','whole',basis='other')

    def test_paid_visits_only(self):
        order=points(10)
        out=[]
        def see(s):
            self.assertNotIn(s,out)
            out.append(s)
            return Vote(None,None)
        logs=search([order],'hold','whole',see)
        self.assertEqual(len(logs),4)
        self.assertEqual(out,[r.picture for r in logs])
        self.assertEqual(tuple(out[:2]),endpoints(order))
        self.assertIsNone(decide(logs))
        self.assertIsNone(decide(logs,require_support=False))
        with self.assertRaises(ValueError):decide(logs+logs)
        with self.assertRaises(ValueError):search([order],'hold','whole',see,limit=True)

    def test_first_two_and_early(self):
        order=points(8)
        branches=[order,order[::-1]]
        a=search(branches,'visible','contact',lambda k:Vote(1,-2),early=True)
        b=search(branches,'hold','whole',lambda k:Vote(-1,2),limit=12)
        self.assertEqual(len(a),2)
        self.assertEqual(len(b),8)
        self.assertEqual([x.picture for x in a],[x.picture for x in b[:2]])
        self.assertEqual(decide(a).picture,'0')
        self.assertIsNone(decide(b))
        self.assertIsNotNone(decide(b,require_support=False))
        with self.assertRaises(ValueError):Check('a',1,1.1,Vote(1,1))

    def test_no_feedback_invariant(self):
        p=points(12)
        def run(v):
            return [x.picture for x in search([p],'visible','contact',lambda k:v,feedback='fixed')]
        self.assertEqual(run(Vote(-2,-3)),run(Vote(4,4)))
        def cond(v):
            return [x.picture for x in search([p],'visible','contact',lambda k:v)]
        self.assertNotEqual(cond(Vote(3,3)),cond(Vote(-3,-3)))

    def test_move_feedback_without_moving_witnesses(self):
        items=points(12)
        seed=endpoints(items)
        known={seed[0]:Vote(-2.,-3.),seed[1]:Vote(2.,3.)}
        def see(k):return known.get(k,Vote(1.,-1.))
        normal=search([items],'visible','contact',see)
        swapped=search([items],'visible','contact',see,swap=True)
        for visits in (normal,swapped):
            self.assertEqual(tuple(r.picture for r in visits[:2]),seed)
            self.assertTrue(all(r.vote==see(r.picture)for r in visits))
            self.assertIn(decide(visits),visits)
        def swapped_read(k):
            return see(seed[1-seed.index(k)]if k in seed else k)
        same=search([items],'visible','contact',swapped_read)
        self.assertEqual([x.picture for x in swapped],[x.picture for x in same])
        self.assertEqual([x.score for x in swapped],[x.score for x in same])


if __name__=='__main__':unittest.main()
