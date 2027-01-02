import unittest

import numpy as np

from sparse_review import Point,Route,_percentile


class SparseTest(unittest.TestCase):
    def setUp(self):
        self.rows=[
            Point('alpha',1,1,1,None),Point('alpha',2,1,.95,None),
            Point('beta',0,0,.9,None),Point('beta',7,None,2.,None),
            Point('beta',3,0,.8,None),Point('alpha',10,10,.4,None)]
        self.z=np.array([[1.,0.],[1,0],[0,1],[0,1],[0,1],[1,0]])
        self.r=Route(self.rows,self.z)

    def test_scoped_coverage(self):
        self.assertEqual(self.r.first(3),(0,2,5))
        self.assertEqual(self.r.first(4),(0,2,5,4))
        self.assertEqual(self.r.first(5),(0,2,5,4,1))
        self.assertEqual(Route(self.rows,self.z,inside=False).first(1),(3,))
        self.assertEqual(Route(self.rows,self.z,spread='none').first(2),(0,1))

    def test_feedback_has_direction(self):
        rows=[Point('clip',i,0,9-i,None)for i in range(5)]
        r=Route(rows,np.eye(2)[[0,1,0,1,0]],spread='none',prior='visual')
        first=r.first(2)
        self.assertEqual(first,(0,1))
        self.assertEqual(r.next(first,(1,-1),1),(2,))
        self.assertEqual(r.next(first,(-1,1),1),(3,))
        self.assertEqual(r.next(first,(0,0),1),(2,))
        self.assertEqual(r.next(first,(-1,0),1),(3,))
        with self.assertRaises(ValueError):
            r.next((1,0),(-1,1),1)

    def test_route_votes_attach_to_matching_requests(self):
        seen=[]
        def ask(*key):
            seen.append(key)
            return -1 if key[0]=='alpha' else 0
        out,charged=self.r.visit(ask,5)
        self.assertEqual((len(seen),charged),(5,3))
        self.assertEqual(list(out),seen)
        self.assertNotIn(('beta',7),out)
        self.assertTrue(all(x<=0 for x in out.values()))
        self.assertEqual(self.r.visit(ask,0),({},0))
        self.assertEqual(len(seen),5)

    def test_independent_inputs(self):
        before=self.r.next((0,2),(1,-1),3)
        self.z[:]=0
        self.rows.clear()
        self.assertEqual(before,self.r.next((0,2),(1,-1),3))

    def test_tied_visual_scores_and_neutral_missing(self):
        np.testing.assert_array_equal(_percentile([3,None,3,7,1]),[.5,.5,.5,1,0])
        np.testing.assert_array_equal(_percentile([None,1]),[.5,.5])
        np.testing.assert_array_equal(_percentile([7,7,1]),[.75,.75,0])
        rows=[Point('f',i,None,1,None)for i in range(11)]
        def visit(buf):
            r=Route(buf,np.ones((len(rows),1)))
            return list(r.visit(lambda *_:0,6)[0])
        self.assertEqual(visit(rows),visit(rows[::-1]))

    def test_small_collections_and_wrong_feedback(self):
        r=Route(self.rows[:1],self.z[:1])
        self.assertEqual(r.visit(lambda *_:1,12),({('alpha',1):1},1))
        for x in (2,-2,True,0.5):
            with self.assertRaises(ValueError):
                r.next((0,),(x,),0)
        with self.assertRaises(ValueError):
            r.next((0,),(),0)
        with self.assertRaises(ValueError):
            r.next((0,),(1,),1)
        with self.assertRaises(ValueError):
            r.visit(lambda *_:float('nan'),1)

    def test_invalid_inputs(self):
        for buf,mat in [([],[]),(self.rows,self.z[:-1]),(self.rows,np.ones(6)),
              (self.rows,np.zeros((6,2))),(self.rows,np.full((6,1),np.inf)),
              (self.rows[:1]*6,self.z)]:
            with self.assertRaises(ValueError):
                Route(buf,mat)
        for args in [('',0,0,0,0),('x',0,1,1,None),('x',0,0,np.inf,1),
                     ('test',0,0,1,float('nan')),('f',-1,None,1,2)]:
            with self.assertRaises(ValueError):
                Point(*args)
        for bad in (-1,3.0,True):
            with self.assertRaises(ValueError):
                self.r.visit(lambda *_:0,bad)


if __name__=='__main__':
    unittest.main()
