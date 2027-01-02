from copy import deepcopy
import unittest

import numpy as np

from budget_search import Source,Index,BudgetSearch,signed_wrist


def pair(sign):
    return [[float(sign),0.,32 if sign>=0 else 33],
            [0.,float(sign),33 if sign>0 else 32]]


def library(n='unit-catalog'):
    g=(1.,1.,-1.,-1.,-1.,-1.,1.,1.)
    idx=Index('clip',g,(False,)*8,g,tuple(range(8)),'median')
    visual=tuple((5-i,i) for i in range(8))
    return BudgetSearch((Source(idx,visual,((None,None),)*8),),np.eye(8),n)


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.b=library()
        self.c=[]
        self.h=[]

    def low(self,keys,task):
        self.c.append((keys,task))
        return [(k,t,[pair(1+t),pair(-1)])for k,t in keys]

    def high(self,k,t,claim,kind):
        self.h.append((k,t,claim,kind))
        return pair(-1)+pair(1)

    def test_exact_cost_and_binding(self):
        receipt=self.b.inspect('phone',3,self.low,self.high)
        a=receipt['body']
        self.assertEqual([len(x)for x,t in self.c],[2,1])
        self.assertEqual(a['low_rows'],12)
        self.assertEqual((len(self.h),a['high_rows']),(2,8))
        chosen=a['high']['body']['choice']
        self.assertEqual(chosen['span'],[1,2,5,6])
        self.assertIn(chosen['tick'],[x['time'] for x in a['low']])
        self.assertEqual(self.b.verify('phone',3,self.low,self.high,receipt),chosen)

    def test_no_positive_does_not_spend_high(self):
        for limit in [0,4]:
            def no(keys,task):
                return [(k,t,[pair(-1),pair(-1)])for k,t in keys]
            d=self.b.inspect('head',limit,no,self.high)['body']
            self.assertEqual(d['high_rows'],0)
            self.assertEqual(d['low_rows'],4*limit)
            self.assertIsNone(d['high']['body']['choice'])
        self.assertEqual(self.h,[])

    def test_batched_static_and_question(self):
        for mode in ('static','visual'):
            self.c.clear()
            for claim,i in [('phone',2),('head',5)]:
                self.b.inspect(claim,2,self.low,self.high,mode=mode)
                self.assertEqual(self.c[-1][0][0],('clip',i))
            self.assertEqual(len(self.c),2)

    def test_authentication(self):
        a=self.b.inspect('head',3,self.low,self.high)
        altered=deepcopy(a)
        altered['body']['low'][0]['score']=99.
        for b,claim,n,doc in [(self.b,'head',4,a),(self.b,'phone',3,a),
                 (self.b,'head',3,altered),(library('another'),'head',3,a)]:
            with self.assertRaises(ValueError):
                b.verify(claim,n,self.low,self.high,doc)
        def shifted(keys,claim):
            return self.low(keys,claim)[::-1]
        with self.assertRaises(ValueError):
            self.b.inspect('head',4,shifted,self.high)
        with self.assertRaises(ValueError):
            self.b.inspect('head',4,lambda *_:[],self.high)
        with self.assertRaises(ValueError):
            self.b.inspect('head',True,self.low,self.high)

    def test_wrist_conflict_abstains(self):
        r=pair(2)
        r[1]=[1.,0.,32]
        self.assertEqual(signed_wrist([pair(-1),r]),0.)
        self.assertEqual(signed_wrist([pair(-3),pair(-2)]),-2.)
        self.assertEqual(signed_wrist([pair(4),pair(1)]),4.)
        u=pair(2)
        u[0][-1]=1000
        self.assertEqual(signed_wrist([pair(-1),u]),0.)
        with self.assertRaises(ValueError):
            signed_wrist([pair(-1),None])

    def test_sources(self):
        t=self.b.sources[0]
        with self.assertRaises(ValueError):
            Source(t.index,t.visual,((None,0.),))
        with self.assertRaises(ValueError):
            Source(t.index,((float('inf'),0.),)*8,t.predicted)
        with self.assertRaises(ValueError):
            BudgetSearch([t,t],np.ones((16,1)),'id')
        with self.assertRaises(ValueError):
            BudgetSearch([t],np.eye(9),'id')


if __name__=='__main__':
    unittest.main()
