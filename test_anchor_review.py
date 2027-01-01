from unittest import TestCase
import numpy as np

import anchor_review as ar
import wrist_budget as wb
from wrist_index import decode


def manual(path,sign,site):
    on = [i for i,v in enumerate(path) if v]
    for a,d in zip(on,on[1:]):
        if not (a<site<d and sign[a]>0 and sign[d]>0):
            continue
        free = [j for j in range(a+1,d) if sign[j]<0]
        if not free or not free[0]<=site<=free[-1]:
            continue
        b,c = free[0],free[-1]
        if b-a>4 or d-c>4 or any(sign[j]==0 for j in range(b,c+1)):
            continue
        return (a,b,c,d)
    return None


class Tests(TestCase):
    def setUp(self):
        self.x = [7.,1.5]+[-1.]*12+[1.5,7.]
        self.y = list(self.x)

    def test_interventions_against_scalar(self):
        rng = np.random.default_rng(42)
        checked = 0
        for n in (10,16,24):
            for _ in range(8):
                x = rng.choice([.2,-1.,-.5,-.4,0.,.3,1.],n).astype(float)
                x[0] = x[-1] = 8.
                x[3:9] = [-.7,-.7,-1.,-1.,-1.,-.7]
                path,_ = wb._paths(x)
                for i in range(n):
                    if not manual(path[0],np.sign(x),i):
                        with self.assertRaises(ValueError):
                            ar.analyze(x,x,i)
                        continue
                    checked += 1
                    p = ar.analyze(x,x,i)
                    self.assertEqual(p.original,manual(path[0],np.sign(x),i))
                    for j in range(n):
                        for col,s,offset in ((p.if_held,1,1),(p.if_free,-1,1+n)):
                            sig = np.sign(x)
                            sig[j] = s
                            self.assertEqual(col[j],manual(path[j+offset],sig,i))
        self.assertGreater(checked,30)

    def test_pays_only_two_indices(self):
        seen = []
        def reader(i):
            seen.append(i)
            return wb.Wrist((6.,7.),(-3.,-4.))
        out = ar.review(self.x,self.y,5,reader,method='end')
        self.assertEqual(list(out['chosen']),[13,12])
        self.assertEqual(seen,[13,12])
        self.assertEqual(out['prior'],(1,2,13,14))
        self.assertEqual(out['updated'],(1,2,11,12))
        self.assertEqual(self.x,self.y)

    def test_preserve_old_when_unobserved(self):
        methods = ar.analyze(self.x,self.x,8).priorities
        for k in methods:
            receipt = ar.review(self.x,self.x,8,lambda i: wb.Wrist(None,None),method=k)
            self.assertEqual(receipt['prior'],receipt['updated'])
            self.assertEqual(len(set(receipt['chosen'])),2)

    def test_anchor_no_longer_valid(self):
        out = ar.review(self.x,self.y,13,lambda i:wb.Wrist((8.,8.),None),method='end')
        self.assertIsNone(out['updated'])
        self.assertEqual(out['site'],13)

    def test_guard_does_not_invent_new_grip(self):
        out = ar.review(self.x,self.x,7,lambda i:wb.Wrist((8.,8.),None),method='near')
        self.assertTrue(all(x['opposed'] for x in out['observations']))
        self.assertEqual(out['updated'],out['prior'])
        other = ar.review(self.x,self.x,7,lambda i:wb.Wrist((8.,8.),None),method='near',policy='replace')
        self.assertIsNone(other['updated'])

    def test_does_not_accept_a_bridge(self):
        x = self.x[:]
        x[7] = 0.
        with self.assertRaises(ValueError):
            ar.analyze(x,x,3)
        x[2:7] = [0.]*5
        with self.assertRaises(ValueError):
            ar.analyze(x,x,8)

    def test_linear_cost_fallback(self):
        p = ar.analyze(self.x,self.y,6)
        c = ar.analyze(self.x,self.y,6,activity=[1.]*16)
        np.testing.assert_allclose(c.priorities['target'],np.asarray(p.priorities['target'])*2.)
        self.assertEqual(c.choose(),p.choose('unweighted'))
        self.assertEqual(p.choose('inner'),(2,13))
        self.assertEqual(p.choose('outer'),(1,14))

    def test_reject_bad_inputs_before_callback(self):
        for bad in [True,-1,len(self.x),0,1.0]:
            with self.assertRaises(ValueError):
                ar.review(self.x,self.y,bad,self.fail)
        for a in [[1.]*15,[float('nan')]*16,[1.01]*16,[-1.]*16]:
            with self.assertRaises(ValueError):
                ar.analyze(self.x,self.y,7,activity=a)
        with self.assertRaises(ValueError):
            ar.review(self.x,self.y,7,self.fail,method='made_up')
