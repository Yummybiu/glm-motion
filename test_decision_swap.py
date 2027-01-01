from unittest import TestCase
from itertools import combinations
import numpy as np
from decision_swap import Ranking,match,overlap,cross,bounds

def sample():
    a=Ranking([1,2,3,4,0],[.1,.2,.3,.2,-np.inf])
    b=Ranking([1,0,3,0,5],[.4,-np.inf,.3,-np.inf,.1])
    return np.array([0,0,0,0,1]),a,b


class TestSwap(TestCase):
    def test_equal_with_ties(self):
        g,a,b=sample()
        x,y,c=match(g,a,b)
        self.assertEqual(c,{0:2,1:0})
        self.assertEqual(x.position.tolist(),[0,2,3,4,0])
        self.assertEqual(y.position.tolist(),[1,0,3,0,0])

    def test_anchor(self):
        g,a,b=sample()
        x,y,c=match(g,a,b,anchor=np.array([1,1,0,0,0],bool))
        self.assertEqual(x.position.tolist(),[0,2,3,4,0])
        self.assertEqual(y.position.tolist(),[1,0,0,0,0])

    def test_explanation(self):
        g,a,b=sample()
        z=overlap(a.position,b.position,[True,True,False,True,False],[True,False,False,False,True])
        self.assertEqual(z['both']['gain'],0)
        self.assertEqual(z['first']['gain'],2)
        self.assertEqual(z['second']['loss'],1)
        self.assertEqual(sum(r['n']for r in z.values()),len(g))

    def test_swap(self):
        v=cross([True,False,True],[True,True,False],[2,4,5],[2,0,6],
                [True,True,True],[True,False,False])
        self.assertEqual(v['cells']['bb']['missing'],1)
        self.assertEqual(v['cells']['aa']['hit'],2)
        self.assertEqual(v['selection']+v['location'],1)
        self.assertEqual(v['selection'],0)
        self.assertEqual(v['interaction'],0)

    def test_all_ties(self):
        r=Ranking([3,5,7,9],[1,1,1,1])
        self.assertEqual(bounds([0]*4,r,[True,False,False,True],{0:2}),
                         {'n':2,'lo':0,'hi':2,'ambiguous':1})

    def test_exhaustive(self):
        rng=np.random.default_rng(42)
        for n in range(1,8):
            for _ in range(12):
                v=rng.integers(0,3,n)
                g=rng.integers(0,2,n)>0
                rank=Ranking(np.arange(1,n+1),v)
                for k in range(n+1):
                    f=bounds([0]*n,rank,g,{0:k})
                    options=[(sum(v[list(o)]),sum(g[list(o)]))for o in combinations(range(n),k)]
                    best=max(x for x,_ in options)
                    allowed=[h for x,h in options if x==best]
                    self.assertEqual((f['lo'],f['hi']),(min(allowed),max(allowed)))

    def test_immutable(self):
        x=np.array([1,0])
        s=np.array([.1,-np.inf])
        v=Ranking(x,s)
        x[:]=2
        s[:]=3
        self.assertEqual(v.position.tolist(),[1,0])
        self.assertEqual(v.confidence.tolist(),[.1,-np.inf])
        with self.assertRaises(ValueError):
            v.position[0]=0

    def test_reject(self):
        for p,s in [([1],[np.inf]),([0],[0]),([0],[np.nan]),([False],[-np.inf]),([-1],[1]),([1],[])]:
            with self.assertRaises(ValueError):
                Ranking(p,s)
        g,a,b=sample()
        with self.assertRaises(ValueError):
            overlap([1],[1],[True],[False])
        with self.assertRaises(ValueError):
            overlap([0],[1],[True],[True])
        with self.assertRaises(ValueError):
            bounds(g,a,[False]*5,{0:0,1:1})
        with self.assertRaises(ValueError):
            match(g,a,b,anchor=[True])
