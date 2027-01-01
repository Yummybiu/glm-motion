from dataclasses import replace
from copy import deepcopy
from unittest import TestCase

import numpy as np

from action_or_edge import Request, Plan, binary
from boundary_arm import Boundaries, Case, configuration, decide, transfer
from event_dispute import Index, Query, Read, Search, spans


def vote(n):
    return [(n,0,32 if n>0 else 33),(0,n,33 if n>0 else 32)]


def reader(i,name,task):
    return vote(-2)+vote(3)


class Example(TestCase):
    def setUp(self):
        g=(1.,1.,-1.,-1.,-1.,-1.,-1.,-1.,1.,1.)
        self.ix=Index('clip',g,tuple(t>0 for t in g),g,tuple(range(10)))
        s=tuple(4. if i==4 else 3. if i==6 else .5 for i in range(10))
        self.q=Query('head',s,s,s,(None,)*10,10)
        self.m=(0.,)*10
        self.job=Plan(self.ix,self.q,self.m)

    def test_not_just_any_action(self):
        self.assertEqual(self.job.first(),Request(4,'head','action'))
        for a,b,task in [(1,-1,'grip'),(0,0,'action'),(1,1,'action'),(None,-1,'action')]:
            t=self.job.second(Read(4,'head',a,b))
            self.assertEqual(task,t.task)
            if task=='action':self.assertEqual(t.tick,6)
            else:
                self.assertEqual((t.tick,t.predicted,t.effect),(1,-1,'extend'))

    def test_verified_budget(self):
        calls=[]
        def record(*args):
            calls.append(args)
            return reader(*args)
        x=self.job.inspect(record)
        self.assertEqual(calls,[(4,'head','action'),(1,'head','grip')])
        self.assertEqual(x['body']['rows'],8)
        out=self.job.verify(reader,x)
        self.assertEqual(out['tick'],4)
        self.assertTrue(out['confirmed_action'])
        self.assertFalse(out['continuity'])
        self.assertEqual(self.job.search.original,((1,2,7,8),))
        self.assertEqual(self.job.inspect(record,limit=1)['body']['images'],1)
        with self.assertRaises(ValueError):self.job.verify(reader,x,limit=1)

    def test_receipt_must_be_replayed(self):
        x=self.job.inspect(reader)
        for k in ('checksum','body'):
            y=deepcopy(x)
            y[k]=None
            with self.assertRaises(ValueError):self.job.verify(reader,y)
        with self.assertRaises(ValueError):self.job.verify(lambda *a:vote(1)*2,x)
        with self.assertRaises(ValueError):self.job.verify(lambda *a:{}[a],x)
        with self.assertRaises(ValueError):
            Plan(self.ix,replace(self.q,claim='phone'),self.m).verify(reader,x)

    def test_refute_then_find(self):
        x=self.job.inspect(lambda i,*a:vote(-1)+vote(-1 if i==4 else 1))
        self.assertEqual(x['body']['choice']['tick'],6)
        no=self.job.inspect(lambda *a:vote(-1)*2)
        self.assertIsNone(no['body']['choice'])
        self.assertEqual(no['body']['rows'],8)
        self.assertIsNone(self.job.inspect(lambda *a:vote(1)*2)['body']['choice'])

    def test_no_paid_positive_tie_break(self):
        alt=Plan(self.ix,self.q,self.m,strategy='alternative')
        self.assertIsNone(alt.inspect(reader)['body']['choice'])
        edge=Plan(self.ix,self.q,self.m,strategy='edge')
        self.assertIn(edge.second(Read(4,'head',1,-1)).tick,(2,7))
        self.assertEqual(edge.inspect(reader)['body']['choice']['tick'],4)

    def test_grip_cannot_claim_action(self):
        r=Request(4,'head','grip')
        for h,e,v in [(3,2,0),(-1,-1,0),(2,-3,1),(-1,2,-1)]:
            x=r.accept(vote(h)+vote(e))
            self.assertEqual(x,Read(4,'head',None,v))
            self.assertFalse(x.support)
        self.assertIsNone(binary([(1,0,999),(1,0,32)]))
        self.assertEqual(binary([(3,0,32),(3,0,32)]),0.)
        for bad in ([(1,0,33)]*2,[(1,0,True)]*2,[(float('nan'),0,32)]*2,[]):
            with self.assertRaises(ValueError):binary(bad)
        with self.assertRaises(ValueError):r.accept(vote(1))

    def test_limits_and_index(self):
        for limit in (True,0,3,-1):
            with self.assertRaises(ValueError):self.job.inspect(reader,limit=limit)
        for a in (Read(0,'head',1,-1),Read(4,'phone',1,-1)):
            with self.assertRaises(ValueError):self.job.second(a)
        for op in (lambda:replace(self.ix,valid=(3,2)),lambda:replace(self.ix,lock=(True,)*10),
                   lambda:replace(self.q,prediction=(np.nan,)*10),
                   lambda:Plan(self.ix,replace(self.q,end=9),self.m),
                   lambda:Plan(self.ix,self.q,(1.1,)*10),
                   lambda:Request(1,'phone','action',1,'extend')):
            with self.assertRaises(ValueError):op()
        self.assertEqual(Plan(replace(self.ix,valid=()),self.q,self.m).inspect(reader)['body']['rows'],0)
        self.assertEqual(Plan(replace(self.ix,valid=(4,)),self.q,self.m).inspect(reader)['body']['rows'],4)
        def change(*a):
            self.job.strategy='alternative'
            return reader(*a)
        with self.assertRaises(ValueError):self.job.inspect(change)

    def test_unknown_does_not_count_as_free(self):
        self.assertFalse(spans(replace(self.ix,grip=self.ix.grip[:4]+(0.,)+self.ix.grip[5:])))
        with self.assertRaises(ValueError):self.ix.after([(4,1),(4,-1)])
        with self.assertRaises(ValueError):self.job.search.resolve(self.q,[Read(5,'head',1,0)]*2)

    def test_counterfactual(self):
        first=Read(4,'head',1,-1)
        b=Boundaries(self.ix)
        cases=b.cases(self.q,first)
        self.assertGreater(len(cases),0)
        for c in cases:
            self.assertNotEqual(c.tick,first.tick)
            self.assertNotEqual(c.old,c.after)
            changed=spans(self.ix,[(c.tick,c.direction)])
            self.assertEqual(c.after,next((w for w in changed if w[1]<=4<=w[2]),None))
        u=Case(2,1,'trim',1.,None,None)
        v=Case(7,-1,'restore',1.,None,None)
        opt=[u,v]
        self.assertEqual(decide(opt,(1.,)*10,{2:0,7:1}),u)
        self.assertEqual(decide(opt,(-1.,)*10,{2:0,7:1}),v)
        with self.assertRaises(ValueError):decide(opt,self.m,{2:0})

    def test_local_pose(self):
        p=np.zeros((10,17,2))
        p[:,5:7,1]=10
        p[:,11:13,1]=90
        p[4,9,0]=30
        f=configuration(p)
        np.testing.assert_allclose(f,configuration(2*p+7))
        self.assertEqual(f.shape,(10,11))
        with self.assertRaises(ValueError):configuration(p[:,:16])
        x=np.ones(10,bool)
        self.assertEqual(transfer(f,~x,self.ix,10),self.m)
        z=transfer(f,x,self.ix,8)
        self.assertEqual(z[8:],(0.,0.))
        x[3:6]=False
        self.assertEqual(transfer(f,x,self.ix,10)[4],0.)
        # Changing a nearby feature cannot update the target's exemplars.
        a=transfer(f,x,self.ix,10)
        f[1]+=100
        self.assertEqual(transfer(f,x,self.ix,10)[0],a[0])
