"""The grip forecast is neither a label nor a free read of the entire video."""
from itertools import product
from unittest import TestCase
import json
import numpy as np
from review_break import paths
import wrist_budget as wb


class BudgetTests(TestCase):
    def test_brute_force_scores_and_paths(self):
        for v in [np.array(x,float) for x in
                  ([0,0,0], [1,-.01,-.02,1,1], [6,-.3,-1,1,-1,.3,7],
                   [0,0,.001,-1,0,0], [-4,-2,-1,-1,-1,-1,10], [-1,0])]:
            n = len(v)
            g,s = wb._paths(v)
            scale,locks = wb._base_scale(v)
            self.assertEqual(g[0].tolist(),paths(v.tolist(),locks.tolist()))
            candidates = np.array(list(product([False,True],repeat=n)))
            def cost(z):
                return ((z*2-1)*.5*np.tanh(v/scale)).sum(-1)-2*(z[:,1:]!=z[:,:-1]).sum(1)
            np.testing.assert_allclose(cost(g),s,rtol=0,atol=1.e-10)
            for i in range(len(s)):
                lock = locks.copy()
                ok = np.ones(len(candidates),bool)
                if i:
                    j = (i-1)%n
                    lock[j] = False
                    ok &= candidates[:,j]==(i<=n)
                    self.assertEqual(g[i,j],i<=n)
                self.assertTrue(g[i,lock].all())
                ok &= candidates[:,lock].all(1)
                self.assertAlmostEqual(cost(candidates)[ok].max(),s[i])

    def test_bounds_and_global_consequence(self):
        x = np.array([4.]+[-1.]*14+[4.])
        g,s = wb._paths(x)
        a,b,v = wb._bounds(g,np.sign(x))
        self.assertEqual(v[0].tolist(),[False]+[True]*14+[False])
        self.assertEqual((a[0,2],b[0,2]),(0,15))
        self.assertEqual(b[11,2],10)
        self.assertEqual(wb._effects(g,np.sign(x))[10,2],1.)
        x[7] = 0.
        self.assertFalse(wb._bounds(g,np.sign(x))[2][0].any())

    def test_cues_use_known_histories_only(self):
        f = np.random.default_rng(42).normal(90,20,(5,2,17,2))
        good = np.array([True,False,True,True,True])
        u,a = wb.cues(f,known=good)
        f[1] += 13.
        v,b = wb.cues(f,known=good)
        np.testing.assert_array_equal(u,v)
        np.testing.assert_array_equal(a,b)
        self.assertEqual((v[1],b[1]),(0.,0.))
        for j in range(4):
            q,c = wb.cues(f,known=good,role=j)
            self.assertTrue(np.all(q<=v+1.e-14))
            np.testing.assert_array_equal(c,b)
        self.assertRaises(ValueError,wb.cues,f,role=True)
        self.assertRaises(ValueError,wb.cues,f,known=good.astype(int))
        self.assertRaises(ValueError,wb.cues,f[:,:,:16])

    def test_cost_is_per_selected_time_and_order_independent(self):
        x = [-1.]*11
        x[4] = 5.
        visits = []
        def read(i):
            self.assertIn(i,(0,3,4,10))
            self.assertNotIn(i,visits)
            visits.append(i)
            return wb.Wrist(*{0:((1,2),None),3:((2,3),None),
                    4:((-1,-2),(-2,-4)),10:((-1,-1),None)}[i])
        r,l,log = wb.amend(x,x,[0,3,4,10],read)
        self.assertEqual(visits,[0,3,4,10])
        self.assertEqual([u['opposed'] for u in log],[True,False,True,False])
        self.assertEqual([u['conflict'] for u in log],[True,True,True,False])
        self.assertEqual(np.flatnonzero(l).tolist(),[3,4])
        self.assertEqual((r[0],r[4],r[10]),(-1.,5.,-1.))
        self.assertTrue(json.dumps(log))
        visits.clear()
        q,ll,_ = wb.amend(x,x,[10,4,3,0],read)
        np.testing.assert_array_equal(r,q)
        np.testing.assert_array_equal(l,ll)
        self.assertEqual(x[3],-1.)

    def test_partial_verdict_is_not_a_free_hand(self):
        self.assertEqual(wb.Wrist(None,(-10,-5)).score,0)
        self.assertFalse(wb.Wrist((2,-5),None).held)
        self.assertTrue(wb.Wrist((2,1),None).held)
        self.assertTrue(wb.Wrist((-1,-2),(-4,-2)).free)
        a = [-1.,1.]
        for k in ('guard','agreement','positive','observe','replace'):
            v,l,_ = wb.amend(a,a,[1],lambda i:wb.Wrist((-1,0),None),policy=k)
            self.assertEqual(v[1],0 if k=='replace' else 1.)
            self.assertFalse(l.any())
        v,l,_ = wb.amend(a,a,[0],lambda i:wb.Wrist((1,-1),(-1,-1)),policy='guard')
        self.assertEqual(v[0],-1.)

    def test_grid_spread_and_equal_limits(self):
        for n in (2,7,51):
            x = np.ones(n)
            p = wb.priorities(x,-x,x,x)
            self.assertEqual(set(p)|{'clock'},set(wb.POLICIES))
            for z in p.values():
                self.assertTrue(np.all((z>=0)&np.isfinite(z)))
                self.assertEqual(len(set(wb.select(z,n))),n)
            for b in (0,1,n//4,n):
                self.assertEqual(len(set(wb.grid(n,b))),b)
                self.assertEqual(wb.select(x,b,spread=False),tuple(range(b)))
        self.assertEqual(wb.select(np.ones(6),2),(0,4))
        self.assertEqual(wb.grid(10,2),(2,7))

    def test_no_motion_does_not_depend_on_motion(self):
        v = np.array([1.,-1,-1,1,-3,2,-2])
        a,b = np.zeros(7),np.ones(7)
        x = wb.priorities(v,v,a,a)
        y = wb.priorities(v,v,b,b)
        np.testing.assert_array_equal(x['no_motion'],y['no_motion'])
        self.assertTrue((y['impact']>x['impact']).all())

    def test_no_reader_call_on_invalid_budget(self):
        x = [0,0,0]
        for q in ([0,0],[1,3],[True],[1.0],[-1]):
            with self.assertRaises(ValueError):
                wb.amend(x,x,q,lambda i:self.fail())
        self.assertRaises(ValueError,wb.amend,x,x,[0],lambda i:self.fail(),policy='oracle')
        self.assertRaises(ValueError,wb.select,x,4)
        self.assertRaises(ValueError,wb.grid,1025,0)
        self.assertRaises(ValueError,wb.priorities,x,x,x,[0,2,0])
        self.assertRaises(ValueError,wb.priorities,x,x,[0,np.nan,1],x)
        self.assertRaises(ValueError,wb.Wrist,(0,True),None)
        self.assertRaises(ValueError,wb.Wrist,None,(1,float('inf')))
