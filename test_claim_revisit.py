import itertools
from dataclasses import replace
import random
import unittest

import numpy as np

import claim_revisit as cr
import claim_reader as rd


def slot(tick,score,force=None):
    return cr.Slot(tick,score,1.-score,3.-score,score,tick,force)


def answer(log,values):
    def see(i,claim,mode):
        log.append(i)
        z=values[i]
        if z is None:return cr.Reading(i,claim,mode,None,False)
        if mode=='binary':return cr.Reading.binary(i,claim,*z)
        return cr.Reading.rank(i,claim,*z)
    return see


class ClaimTest(unittest.TestCase):
    def test_nomination(self):
        for scores,reason in [([0,-1],'empty'),([4,4,4],'tied'),([2,2,1],'pair'),([1],'unique')]:
            deck=[slot(i,v)for i,v in enumerate(scores)]
            ref=cr.prepare('k','phone',deck)
            self.assertEqual(ref.status,reason)
            for x in itertools.permutations(deck):self.assertEqual(cr.prepare('k','phone',x),ref)

    def test_tied_cannot_spend_one_or_guess(self):
        p=cr.prepare('k','phone',[slot(0,2),slot(1,2),slot(2,1)])
        log=[]
        see=answer(log,{0:(1.,1.),1:(3.,-1.)})
        self.assertIsNone(cr.run(p,see,limit=1).pick)
        self.assertEqual(log,[])
        self.assertIsNone(cr.run(p,see).pick)
        self.assertEqual(set(log),{0,1})
        r=cr.run(p,answer([],{0:(1.,1.),1:None}))
        self.assertEqual(r.reason,'incomplete_pair')
        fixed=cr.run(p,answer([],{0:(1.,1.),1:(3.,2.)}))
        self.assertEqual(fixed.pick.tick,1)
        self.assertEqual(fixed.rows,4)

    def test_switch_and_stopping(self):
        p=cr.prepare('s','phone',[slot(1,4),slot(2,3),slot(11,2)])
        for first,target in [((-3.,1.),2),((-1.,-1.),11),((1.,1.),1)]:
            v={1:first,2:(2.,3.),11:(1.,1.)}
            log=[]
            r=cr.run(p,answer(log,v))
            self.assertEqual(r.pick.tick,target)
            self.assertEqual(log,[1] if target==1 else [1,target])
            self.assertEqual(r.rows,2*len(log))
        r=cr.run(p,answer([],{1:(1.,1.),2:(3.,3.)}),continue_on_pass=True)
        self.assertEqual(r.pick.tick,2)

    def test_role_changes_reader(self):
        deck=[slot(1,3),slot(2,2),slot(9,1)]
        p=cr.prepare('s','head',deck)
        r=cr.run(p,answer([],{1:(1.,2.),2:(2.,1.)}))
        self.assertEqual(r.pick.tick,2)
        self.assertEqual(r.rows,10)
        r=cr.run(p,answer([],{1:(1.,2.)}),reader='reverse')
        self.assertEqual(r.pick.tick,1)
        self.assertEqual(r.rows,2)

    def test_forecast_swap(self):
        s=[slot(2,4),slot(9,2,(1.,0.,-1.)),slot(5,1,(-1.,0.,1.))]
        p=cr.prepare('s','head',s)
        self.assertEqual(p.alternative('hold',False),9)
        self.assertEqual(p.alternative('e2d',False),5)
        self.assertIn(p.alternative('mix.e2d',False),(5,9))
        x=cr.prepare('s','head',[replace(t,forecasts=None)for t in s])
        self.assertEqual(x.alternative('e2d',False),9)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):cr.prepare('s','phone',[slot(0,1),slot(0,2)])
        with self.assertRaises(ValueError):cr.prepare('s','ear',[])
        with self.assertRaises(ValueError):slot(1,float('nan'))
        with self.assertRaises(ValueError):slot(1,1,(0.,0.))
        with self.assertRaises(ValueError):slot(True,1)
        with self.assertRaises(ValueError):cr.Reading(3,'head','binary',1,False)
        with self.assertRaises(ValueError):cr.Reading(3,'head','rank',None,True)
        p=cr.prepare('s','head',[slot(0,2)])
        with self.assertRaises(ValueError):cr.run(p,answer([],{}),limit=3)
        with self.assertRaises(ValueError):cr.run(p,lambda *x:cr.Reading(0,'phone','rank',0.,True))
        with self.assertRaises(ValueError):replace(p,rival=1)
        with self.assertRaises(ValueError):replace(p,alternatives=(('near',0),))

    def test_random_budget(self):
        rng=random.Random(92991)
        for _ in range(120):
            scores=[rng.randrange(-5,5)for _ in range(rng.randrange(12))]
            d=[slot(i,v)for i,v in enumerate(scores)]
            p=cr.prepare('k',rng.choice(cr.CLAIMS),d)
            values={i:(rng.randrange(-2,3),rng.randrange(-2,3))for i in range(len(d))}
            for route in cr.CLUES:
                order=[]
                z=cr.run(p,answer(order,values),route=route)
                self.assertEqual([x.tick for x in z.reads],order)
                self.assertLessEqual(len(order),2)
                self.assertEqual(len(set(order)),len(order))
                if z.pick:
                    self.assertIn(z.pick,z.reads)
                    self.assertTrue(z.pick.score>0)
                if route!='weak':self.assertTrue(all(scores[i]>0 for i in order))


class SingleReading(unittest.TestCase):
    def test_binary(self):
        rows=[[3,1,0,0,0,32],[1,2,0,0,0,33]]
        a=rd.response(2,'phone','binary',rows)
        self.assertEqual(a.score,1.5)
        rows[1][-1]=100
        self.assertIsNone(rd.response(2,'phone','binary',rows).score)
        rows[0][-1]=33
        with self.assertRaises(ValueError):rd.response(2,'phone','binary',rows)

    def test_rank_rotation(self):
        rows=[]
        for i in range(5):
            vals=[1,4,2,0,-1]
            v=vals[i:]+vals[:i]
            rows.append(v+[32+v.index(4)])
        self.assertAlmostEqual(rd.response(1,'head','rank',rows).score,2.)
        self.assertFalse(rd.response(1,'phone','rank',rows).passed)
        self.assertTrue(rd.response(1,'phone','rank',rows).weak)
        with self.assertRaises(ValueError):rd.response(1,'head','rank',rows[:-1])

    def test_receipt_identity(self):
        image=np.zeros((280,280,3),np.uint8)
        x=rd.key(image)
        rows=[[3,1,0,0,0,32],[1,2,0,0,0,33]]
        note=rd.receipt('v1',x,'phone','binary',rows)
        self.assertTrue(rd.require(3,'v1',x,'phone','binary',note).passed)
        for args in [('v2',x,'phone'),('v1',rd.key(image+1),'phone'),('v1',x,'head')]:
            with self.assertRaises(ValueError):rd.require(3,*args,'binary',note)
        note['rows'][0][0]=42
        with self.assertRaises(ValueError):rd.require(3,'v1',x,'phone','binary',note)
        with self.assertRaises(ValueError):rd.key(image[0])
        with self.assertRaises(ValueError):rd.receipt('v1','b','phone','binary',rows)


if __name__=='__main__':unittest.main()
