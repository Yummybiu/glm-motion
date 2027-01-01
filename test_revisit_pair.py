from unittest import TestCase
from dataclasses import replace
import revisit_pair as rp
from wrist_pair import Decision, prompts

YES=Decision(7.,4.)
NO=Decision(-3.,-4.)
MIX=Decision(2.,-3.)
BOUNDS=(1,2,13,14)
X=[7.,1.5]+[-1.]*12+[1.5,7.]


def fake(a,b,invalid=None):
    rows = []
    for key,_ in prompts(True):
        sense=(a,b)[int(key[-2])]
        flipped=key[-1]=='1'
        val=3.*sense*(-1 if flipped else 1)
        rows.append([val,0.,99 if key==invalid else (32 if val>0 else 33)])
    return rows


class TestPair(TestCase):
    def test_alignment(self):
        a,b = fake(1,-1),fake(-1,1)
        self.assertEqual(rp.aligned(a,b),(Decision(3.,3.),Decision(-3.,-3.)))
        self.assertEqual(rp.aligned(b,a,'visible',strict=True)[0].stable,-1)
        self.assertIsNone(rp.aligned(a,fake(-1,1,'hold10'))[0])
        self.assertEqual(rp.aligned(a,a)[0].stable,0)
        self.assertEqual(rp.aligned(a,a,strict=True),(None,None))

    def test_inconsistent_rows(self):
        a,b = fake(1,-1),fake(-1,1)
        a[1][2]=32
        with self.assertRaises(ValueError):
            rp.aligned(a,b)
        with self.assertRaises(ValueError):
            rp.aligned(b,[1,2])
        with self.assertRaises(ValueError):
            rp.aligned(b,b,strict=1)

    def test_feedback_two_and_only_two(self):
        for v,j in ((YES,11),(NO,14),(MIX,12),(None,12)):
            log=[]
            def get(i):
                self.assertNotIn(i,log)
                log.append(i)
                return v if i==13 else NO
            r = rp.acquire(BOUNDS,get)
            self.assertEqual(log,[13,j])
            self.assertEqual(r.positions,(13,j))
            self.assertEqual(r.data,(v,NO))
            with self.assertRaises(ValueError):
                replace(r,positions=(13,10))

    def test_double_is_conditioned_on_first(self):
        log=[]
        def one(i):
            log.append(i)
            return YES
        def pair(i,j):
            log.append((i,j))
            return (NO,NO)
        v = rp.acquire(BOUNDS,one,compare=pair)
        self.assertEqual(log,[13,(13,11)])
        self.assertEqual((v.first,v.data),(YES,(NO,NO)))
        self.assertEqual(rp.revise(X,X,6,v)['updated'],BOUNDS)
        log.clear()
        v = rp.acquire(BOUNDS,one,compare=pair,second=14)
        self.assertEqual(log,[(13,14)])
        self.assertIsNone(v.first)

    def test_counterfactual(self):
        self.assertEqual(rp.acquire(BOUNDS,lambda i:NO,invert=True).positions,(13,11))
        self.assertEqual(rp.acquire(BOUNDS,lambda i:YES,invert=True).positions,(13,14))
        self.assertEqual(rp.choices((0,1,1,2)),(2,2,2))
        self.assertEqual(rp.choices((0,1,2,3)),(3,1,1))
        self.assertEqual(rp.choices((0,1,3,7)),(7,2,1))

    def test_no_read_on_bad_request(self):
        def read(i):
            raise AssertionError('attempted to read')
        for q in (True,13,17,0,-1):
            with self.assertRaises(ValueError):
                rp.acquire(BOUNDS,read,second=q)
        for b in ((0,3,2,7),(0,1,3,9),(0,1,1,1),[0,1,2],(False,1,3,4)):
            with self.assertRaises(ValueError):
                rp.acquire(b,read)

    def test_keeps_missing(self):
        v = rp.acquire(BOUNDS,lambda i:None)
        for p in ('guard','agreement','replace','positive','observe'):
            t = rp.revise(X,X,6,v,policy=p)
            self.assertEqual(t['prior'],t['updated'])
            self.assertTrue(all(k['prior']==k['value']for k in t['trace']))

    def test_revise_by_one_second(self):
        old=X.copy()
        visit,out = rp.revisit(X,X,6,lambda i:YES if i==13 else NO)
        self.assertEqual(visit.positions,(13,11))
        self.assertEqual(out['site'],6)
        self.assertEqual(out['prior'],BOUNDS)
        self.assertEqual(out['updated'],(1,2,12,13))
        self.assertEqual(X,old)
        self.assertTrue(out['trace'][0]['conflict'])
        self.assertTrue(out['review_only'])
        with self.assertRaises(ValueError):
            rp.revise(X,X,15,visit)
        with self.assertRaises(ValueError):
            rp.revise(X[:-4],X[:-4],6,visit)

    def test_rejects_bad_answers(self):
        with self.assertRaises(ValueError):
            rp.acquire(BOUNDS,lambda i:(-1,2))
        with self.assertRaises(ValueError):
            rp.acquire(BOUNDS,lambda i:YES,compare=lambda a,b:(YES,))
        with self.assertRaises(ValueError):
            rp.acquire(BOUNDS,lambda i:YES,compare=lambda a,b:(NO,True))
        for args in ((1,1),(True,1),(-1,10),(0,3,5)):
            with self.assertRaises(ValueError):
                rp.Visit(BOUNDS,args,'given',None,(YES,NO))
