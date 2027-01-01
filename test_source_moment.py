import unittest

import numpy as np

from support_view import support_boxes, contexts
from source_moment import Snapshot, Selection, evaluate, paired, STATES, QUESTIONS


class TestContext(unittest.TestCase):
    def test_wide_and_lower_context(self):
        arms={'0':{'box':[300,100,400,200]},'1':{'box':[430,110,530,210]}}
        a,b=support_boxes(arms,1280,720)
        self.assertEqual(a,(55,0,775,720))
        self.assertEqual(b,(191,6,639,454))
        self.assertEqual((a,b),support_boxes(dict(reversed(list(arms.items()))),1280,720))

    def test_edges(self):
        for x in (0,24,164,960,1120):
            for y in (0,55,500,560):
                arms={'1':{'box':[x,y,x+160,y+160]}}
                for a,b,c,d in support_boxes(arms,1280,720):
                    self.assertTrue(0<=a<=x<x+160<=c<=1280)
                    self.assertTrue(0<=b<=y<y+160<=d<=720)
                    self.assertEqual(c-a,d-b)

    def test_too_far_apart(self):
        a,b=support_boxes({'0':{'box':[0,0,100,100]},'1':{'box':[1180,0,1280,100]}},1280,720)
        self.assertEqual(a,b)
        self.assertEqual(a,(280,0,1000,720))

    def test_rgb(self):
        frame=np.empty((128,256,3),np.uint8)
        frame[:]=[1,2,3]
        for box,z in contexts(frame,{'0':{'box':[0,0,32,32]}}):
            self.assertEqual(z.shape,(280,280,3))
            self.assertTrue((z==[3,2,1]).all())
        self.assertTrue((frame==[1,2,3]).all())

    def test_reject(self):
        for arms in ({},{1:{'box':[0,0,32,32]}},{'0':None},{'0':{'box':[0,0,32,31]}},
                     {'1':{'box':[True,0,8,7]}},{'0':{'box':[-1,0,7,8]}}):
            with self.assertRaises(ValueError):support_boxes(arms,128,64)
        with self.assertRaises(ValueError):contexts(np.zeros((128,256,4),np.uint8),{})


class TestRelations(unittest.TestCase):
    def setUp(self):
        self.items=tuple(Snapshot(k,j,s) for j,(k,s) in enumerate(zip(
            'abcde',('unclear','lifted','plate','supported','free'))))
        self.v='visible_free'
        self.h='grasp_not_raised'

    def test_all_statuses(self):
        for k,r in STATES.items():
            self.assertTrue(all(i>=j for i,j in zip(r,r[1:])))
            x=Snapshot('s',1,k)
            for q in QUESTIONS:
                self.assertFalse(x.test(q)==x.test(q,opposite=True)==1)
        self.assertEqual([x.test(self.v) for x in self.items],[0,-1,-1,-1,1])
        self.assertEqual([x.test(self.h) for x in self.items],[0,-1,-1,1,-1])
        for k in ('contact_unknown','grasp_unknown','lift_unknown'):
            self.assertEqual(Snapshot('x',2,k).test(self.h),0)

    def test_accounting(self):
        paid=('a','b','c','d')
        a=evaluate(self.items,Selection(self.h,paid,'a',1))
        self.assertFalse(a.first)
        self.assertTrue(a.reached)
        self.assertEqual(a.issued,0)
        b=evaluate(self.items,Selection(self.h,paid,'d',0))
        self.assertEqual(b.chosen,1)
        self.assertIsNone(b.issued)
        c=evaluate(self.items,Selection(self.v,paid,'c',.1))
        self.assertFalse(c.reached)
        self.assertEqual(c.issued,-1)
        self.assertEqual(c.state,1)
        self.assertEqual(evaluate(self.items[:1],Selection(self.h,(),None,None)).state,0)

    def test_both(self):
        f=Selection(self.v,('b','e'),'e',1)
        h=Selection(self.h,('d','a','b'),'d',1)
        b=paired(iter(self.items),f,h)
        self.assertTrue(b['both'])
        self.assertEqual(b['reads'],5)
        z=paired(self.items,h,Selection(self.h,h.visits,'b',1),shared=True)
        self.assertTrue(z['both'])
        self.assertEqual(z['reads'],3)
        repeated=Selection('visible_not_raised',('d','e'),'e',1)
        self.assertFalse(paired(self.items,f,repeated)['eligible'])
        with self.assertRaises(ValueError):paired(self.items,f,h,shared=True)
        with self.assertRaises(ValueError):paired(self.items,h,h)

    def test_unpaid(self):
        for votes,choice,m in [(('a',),'b',1),(('a','a'),'a',1),(('a',),'a',None),
                              (('a',),None,2),(('b',),'b',float('nan'))]:
            with self.assertRaises(ValueError):Selection(self.h,votes,choice,m)
        with self.assertRaises(ValueError):evaluate(self.items,Selection(self.h,('x',),'x',1))
        with self.assertRaises(ValueError):evaluate(self.items,Selection(self.h,('b',),'b',1),limit=0)
        with self.assertRaises(ValueError):evaluate(self.items*2,Selection(self.h,(),None,None))
        with self.assertRaises(ValueError):Snapshot('!',True,'free')


if __name__=='__main__':unittest.main()
