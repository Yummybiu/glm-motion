import unittest
import numpy as np

from interruption import Evidence, verdict, priorities, next_slots, search


def pose(n=9):
    x = np.zeros((n,17,2))
    x[:,5:7,1] = -70
    x[:,11:13,1] = 30
    x[1:-1,9:11,1] = np.arange(n-2)[:,None]*20
    return x


class Interruptions(unittest.TestCase):
    def test_role_of_each_wrist_and_opposite_instruction(self):
        g = [[1.,2.],[-5.,-4.]]
        v = [[2.,1.],[-3.,-4.]]
        self.assertEqual(verdict(g,v,'regrip'),Evidence(1.,True))
        self.assertEqual(verdict(g,v,'release'),Evidence(-2.,False))
        x = [[-1.,-2.],[-3.,-5.]]
        self.assertEqual(verdict(x,v,'release'),Evidence(1.,True))
        self.assertEqual(verdict(x,v,'regrip'),Evidence(-2.,False))
        self.assertRaises(ValueError,verdict,x,v,'no')

    def test_cannot_infer_empty_from_order_conflict_or_absence(self):
        for g in [[[2,-2],[-1,-1]],[[0,0],[-1,-1]]]:
            for target in ['regrip','release']:
                a = verdict(g,[[1,1],[-1,-1]],target)
                b = verdict(g,[[1,-1],[-1,-1]],target)
                self.assertLessEqual(a.support,0.)
                self.assertTrue(a.near)
                self.assertFalse(b.near)
                self.assertEqual(a.support,b.support)
        for missing in ([[1,2]],[],[[1,1],[1,np.nan]]):
            self.assertRaises(ValueError,verdict,missing,[[1,2],[1,2]],'release')

    def test_actual_callback_and_equal_endpoints(self):
        read = []
        def check(i):
            read.append(i)
            return Evidence(3 if len(read)==1 else -1,True)
        a = search(pose(),check,endpoints=(3.,1.))
        self.assertEqual(a['internal'],2)
        self.assertEqual(a['external'],2)
        self.assertEqual(read,[r['offset'] for r in a['trace']])
        self.assertEqual(a['trace'][1]['action'],'near')
        self.assertIsNone(a['offset'])
        self.assertEqual(a['status'],'insufficient_evidence')
        read.clear()
        b = search(pose(),check,endpoints=(1.,2.))
        self.assertEqual(b['offset'],read[0])
        self.assertEqual(b['status'],'possible_interruption')

    def test_winner_tie_goes_to_earlier_witness(self):
        p = pose()
        q = search(p,lambda i:Evidence(2.,False),criterion='low_wrists',budget=7)
        self.assertEqual(q['offset'],1)
        self.assertEqual(q['trace'][0]['offset'],7)
        self.assertEqual({a['offset'] for a in q['trace']},set(range(1,8)))

    def test_condition_only_changes_later_actions(self):
        off = search(pose(),lambda i:Evidence(-3.,False))
        on = search(pose(),lambda i:Evidence(-3.,True))
        self.assertEqual(off['trace'][0]['offset'],on['trace'][0]['offset'])
        self.assertNotEqual(off['trace'][1]['offset'],on['trace'][1]['offset'])
        self.assertEqual([x['offset'] for x in on['trace']],[7,6])
        self.assertIsNone(on['offset'])
        frozen = search(pose(),lambda i:Evidence(-3.,True),policy='explore')
        self.assertEqual(off['trace'][1]['offset'],frozen['trace'][1]['offset'])

    def test_translation_scale_and_geometry(self):
        p = pose()
        for goal in ['low_wrists','deviation']:
            a,u = priorities(p,criterion=goal)
            b,v = priorities(p*1.5+[10,45],criterion=goal)
            np.testing.assert_allclose(a,b)
            np.testing.assert_allclose(u,v)
        self.assertRaises(ValueError,priorities,p,criterion='quality')
        for bad in [None,np.ones((4,16,2)),np.zeros((2,17,2)),np.full((6,17,2),np.nan)]:
            self.assertRaises(ValueError,priorities,bad)

    def test_degenerate_motion_exhaustion_and_no_repeats(self):
        p = np.zeros((6,17,2))
        info = search(p,lambda i:Evidence(0.,True),budget=4)
        self.assertIsNone(info['offset'])
        self.assertEqual([r['offset'] for r in info['trace']],[1,2,3,4])
        z,v = priorities(p)
        for hist,near in [([[-1]],True),([[1,1]],True),([[6]],False),
                          ([[1.]],True),([[0,1,2,3]],False),([[0]],0)]:
            self.assertRaises(ValueError,next_slots,z[None],v[None],hist,[near])
        self.assertRaises(ValueError,next_slots,z[None],v[None],np.zeros((1,0),int),[True])

    def test_charges_and_malformed_outputs(self):
        def read(i):
            return Evidence(0.,False)
        for budget in [True,1.2,0,8]:
            self.assertRaises(ValueError,search,pose(),read,budget=budget)
        for endpoints in [[0],[1,np.inf],['1','2']]:
            self.assertRaises(ValueError,search,pose(),read,endpoints=endpoints)
        for score,near in [(False,True),(1.,1),(np.nan,False)]:
            self.assertRaises(ValueError,Evidence,score,near)
        self.assertRaises(ValueError,search,pose(),lambda i:None)
        self.assertRaises(ValueError,search,pose(),None)
        self.assertRaises(ValueError,search,pose(),read,policy='skip')

    def test_batch_is_independent_of_other_queries(self):
        z,v = priorities(pose())
        a = np.stack([z[::-1],z,z])
        b = np.stack([v[::-1],v,v])
        hist = np.array([[0],[6],[6]])
        local = np.array([True,False,True])
        batch = next_slots(a,b,hist,local)
        each = [next_slots(x[None],y[None],h[None],[q])[0] for x,y,h,q in zip(a,b,hist,local)]
        self.assertEqual(batch.tolist(),each)
        self.assertEqual(batch[0],1)
        self.assertEqual(batch[2],5)


if __name__=='__main__':
    unittest.main()
