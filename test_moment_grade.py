import unittest
from itertools import product, permutations
import numpy as np
from moment_grade import CELLS, grade, independent, pair_rows


class MomentGradeTests(unittest.TestCase):
    def test_all_orientations(self):
        for a,b in product([1,-1],repeat=2):
            s=[a,-a,b,-b]
            g=grade(s,independent(s))
            self.assertTrue(all(g[k] for k in ('xor4','class4','find4','find2','possible4','possible2')))
            self.assertEqual(len(set(g['pick'])),4)
            self.assertTrue(all(g['two']))

    def test_missing_truth(self):
        g=grade([1,0,1,-1],independent([1,-1,1,-1]))
        self.assertEqual(g['value'],[0,1,-1,-1])
        self.assertEqual(g['correct'],[True,True,False,False])
        self.assertFalse(g['possible2'])
        self.assertFalse(g['class4'])
        self.assertFalse(g['find4'])

    def test_duplicates_can_have_both_opposites(self):
        g=grade([1,-1,-1,1],independent([1,1,-1,1]))
        self.assertEqual(g['pick'],[-1]*4)
        self.assertTrue(g['possible2'])
        self.assertEqual(sum(g['right']),2)
        self.assertFalse(g['find2'])

    def test_single_side_cap(self):
        for i,j in product([-1,1],repeat=2):
            for p in ([i,j,i,j],[i,i,j,j]):
                t=independent([1,-1,-1,1])
                t[:,0]=p
                g=grade([1,-1,-1,1],t)
                self.assertEqual(sum(g['right']),2)
                self.assertLessEqual(sum(g['two']),2)
                self.assertFalse(g['xor4'])

    def test_invalid_is_local(self):
        t=independent([1,-1,-1,1])
        t[1,0]=np.nan
        g=grade([1,-1,-1,1],t)
        self.assertEqual(g['answer'],[1,0,-1,1])
        self.assertEqual(sum(g['right']),3)
        self.assertTrue(g['find4'])
        t[1,1:]=np.nan
        g=grade([1,-1,-1,1],t)
        self.assertEqual(g['pick'],[-1]*4)
        self.assertEqual(sum(g['got']),3)

    def test_display_and_digest_are_different(self):
        y=[1,-1,-1,1]
        z=independent(y)
        for pictures in permutations('abcd'):
            cache={}
            for (i,j),v in zip(CELLS,z):
                a,b=pictures[i],pictures[j]
                u=v if a<b else v[[0,1,3,2,4]]
                cache[tuple(sorted([a,b]))]=d={}
                for direction in (0,1):
                    r=int(a>b)^direction
                    d['pad',r]=u.copy()
                    d['drop1',r]=u.copy()+direction
                    d['drop2',r]=u.copy()+1-direction
            for display in ('both','early','late'):
                self.assertTrue(np.array_equal(pair_rows(pictures,cache,direction=display)('pad'),z))
                for drop,offset in [('early',0),('late',1)]:
                    result=pair_rows(pictures,cache,direction=display,drop=drop)('x')
                    self.assertTrue(np.array_equal(result,z+offset))

    def test_sign_vs_rank_and_rejection(self):
        a=independent([4.,-3.,-1.,2.],total=True)
        a[:,0]=0
        g=grade([1,-1,-1,1],a)
        self.assertFalse(g['xor4'])
        self.assertTrue(g['find4'])
        for y in ([True,False,True,True],[1,1,1,18],[1,2],['1']*4):
            with self.assertRaises(ValueError):
                grade(y,a)
        with self.assertRaises(ValueError):
            pair_rows('aaaa',{})
        with self.assertRaises(ValueError):
            pair_rows('abcd',{},direction='auto')
        with self.assertRaises(ValueError):
            independent([1,1,1,float('inf')])
        with self.assertRaises(ValueError):
            grade([1,-1,-1,1],np.full((4,5),np.inf))
