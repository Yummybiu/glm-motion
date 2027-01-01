from dataclasses import replace
from unittest import TestCase
import numpy as np
from library_look import Allocation,Directory,Rule,review,search


def make():
    # A and B have very similar motion. Same clock in two unrelated movies.
    p=np.asarray([[1,.6,0,0],[.85,.7,0,0],[.20,1,0,0],[.8,.7,0,0],[0,.7,0,.98]],float)
    return Directory((0,0,0,1,1),(0,0,0,0,1),(2,3,7,2,6),
                     (1,0,2,3,4),np.stack([p,p[:,[1,0,2,3]]*.18+.82*p],1))


class LibraryTests(TestCase):
    def test_change_only_question(self):
        d=make()
        self.assertEqual(Allocation(d,'A').next(),0)
        self.assertEqual(Allocation(d,'B').next(),2)
        self.assertEqual(Allocation(d,'D').next(),4)
        self.assertEqual(Allocation(d,'A',rule=Rule(orientation='wrong')).next(),2)
        self.assertEqual(Allocation(d,'AB').next(),Allocation(d,'BA').next())

    def test_ledger_and_binary(self):
        d=make()
        paid=[]
        def read(i):
            self.assertNotIn(i,paid)
            paid.append(i)
            return {0:[5,0,0,0],2:[0,6,0,0]}.get(i)
        def confirm(i,c):
            self.assertIn(i,paid)
            return (1,2) if c=='A' else (-1,1)
        out=search(d,'AB',read,confirm,budget=4)
        self.assertEqual(len(paid),4)
        self.assertEqual(len(out['checks']),2)
        self.assertEqual([u['site'] for u in out['visits']],paid)
        self.assertEqual(out['answers']['A']['site'],0)
        self.assertEqual(out['answers']['B']['reason'],'rejected')

    def test_fresh_feedback_and_local_time(self):
        d=make()
        p=Allocation(d,'A')
        pt=p.next()
        p.accept(pt,(0.,1.,0.,0.))
        # Same local time and same interval number cannot share absolute residuals.
        np.testing.assert_array_equal(p._shift[3:],0.)
        self.assertGreater(np.abs(p._shift[0]).sum(),0)
        q=Allocation(d,'A',rule=Rule(transfer=False))
        q.accept(q.next(),(0.,1.,0.,0.))
        np.testing.assert_array_equal(q._expert[3:],0.)
        self.assertGreater(np.abs(p._expert[3:]).sum(),0)
        self.assertEqual(Allocation(d,'A').next(),0)

    def test_missing_reads_cost_a_slot(self):
        def nope(*args): self.fail()
        v=search(make(),'AB',lambda i:None,nope,budget=32,rule=Rule(priority='first'))
        self.assertEqual(len(v['visits']),2)
        v=search(make(),'AB',lambda i:None,nope,budget=32,rule=Rule(priority='each'))
        self.assertEqual(len(v['visits']),5)
        self.assertTrue(all(x['site'] is None for x in v['answers'].values()))
        self.assertEqual(set(q['site'] for q in v['visits']),set(range(5)))

    def test_no_evidence_from_ties_or_background(self):
        d={0:[5,5,0,0],1:[4,0,0,0],2:[4,0,0,0],4:[-1,-1,0,0]}
        ans,c=review(d,'AB',lambda *args:self.fail())
        self.assertEqual(c,[])
        self.assertEqual((ans['A']['reason'],ans['B']['reason']),('tie','no_support'))
        del d[2]
        ans,c=review(d,'A',lambda *args:None)
        self.assertEqual(ans['A']['reason'],'missing')
        self.assertEqual(c[0]['site'],1)

    def test_no_out_of_order_bypass(self):
        d=make()
        q=Allocation(d,'A',budget=1)
        self.assertRaises(ValueError,q.accept,0,None)
        self.assertEqual(q.next(),0)
        self.assertRaises(RuntimeError,q.next)
        self.assertRaises(ValueError,q.accept,1,None)
        self.assertRaises(ValueError,q.accept,0,[.4,.4,.4,0])
        self.assertRaises(ValueError,q.accept,0,[-1.,0,0,0])
        q.accept(0,None)
        self.assertIsNone(q.next())
        self.assertRaises(ValueError,q.accept,0,None)
        r=q.log()
        r[0]['site']=3
        self.assertEqual(q.log()[0]['site'],0)

    def test_no_scores_in_static_schedule(self):
        d=make()
        s=search(d,'BA',lambda i:[2,1,-1,0],lambda *a:(1,1),rule=Rule(feedback=False))
        t=search(d,'AB',lambda i:[0,7,-1,0],lambda *a:(1,1),rule=Rule(feedback=False))
        self.assertEqual([r['site'] for r in s['visits']],[r['site'] for r in t['visits']])
        for r in s['visits']:
            self.assertFalse(any(r['strongest']))

    def test_index_validation(self):
        d=make()
        self.assertRaises(ValueError,replace,d,expected=d.expected*2)
        self.assertRaises(ValueError,replace,d,local=(1,1,2,3,4))
        self.assertRaises(ValueError,replace,d,tie=(1,0,2,3,1))
        self.assertRaises(ValueError,Allocation,d,'AA')
        self.assertRaises(ValueError,Allocation,d,'ABC')
        self.assertRaises(ValueError,Allocation,d,'A',budget=True)
        self.assertRaises(ValueError,Rule,feedback=1)
        with self.assertRaises(ValueError):
            d.expected[0]=0
