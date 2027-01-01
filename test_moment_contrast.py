from unittest import TestCase
import numpy as np
from moment_pair import STATES
from moment_grade import independent,grade
from moment_contrast import (BASIS,examine,residual,separate,contrast_rows,
                              decompose,submit,PairReference)

Y=(1,-1,-1,1)
GOOD=independent([4.,-4.,-4.,4.],total=True)
BIAS=np.array([50.,-17.,12.,16.,-11.])
HISTORY=('one',['a','b','c','d'],Y,GOOD+BIAS)


class ContrastTests(TestCase):
    def test_exact_basis(self):
        for state,v in zip(STATES, BASIS):
            self.assertEqual(list(v),[1.,*state,state[0]*state[1]])
        rng=np.random.default_rng(42)
        d=rng.normal(size=(130,4))
        np.testing.assert_allclose(decompose(d)@BASIS.T,d,atol=1.e-14)
        np.testing.assert_allclose(separate(d[:,[0,2,1,3]]),separate(d)[:,::-1])
        np.testing.assert_allclose(separate(d+np.arange(len(d))[:,None]),separate(d),atol=1.e-13)

    def test_letter_offset_can_hide_good_ranking(self):
        t=GOOD+BIAS
        o=examine(Y,t)
        self.assertEqual(o['binary']['positive'],4)
        self.assertEqual(o['binary']['hits'],2)
        self.assertEqual(o['binary']['direction4'],1)
        self.assertEqual(o['native']['class4'],0)
        self.assertEqual(o['native']['find4'],1)
        self.assertEqual(o['center']['class4'],1)
        self.assertTrue(o['center']['xor4'])
        self.assertTrue(grade(Y,residual(t))['find4'])

    def test_single_side_only(self):
        m=np.stack([np.array([a,a,-a,-a])for a in [2.,2.,-2.,-2.]])
        v=examine(Y,np.column_stack((m[:,0],m)))
        self.assertEqual(v['early']['moves'],2)
        self.assertEqual(v['late']['moves'],0)
        self.assertEqual(v['late']['tie'],2)
        self.assertFalse(v['binary']['direction4'])
        self.assertEqual(v['native']['find4'],0)
        self.assertFalse(v['linear']['class4'])

    def test_both_images_and_swaps(self):
        for a,b in STATES:
            y=[a,-a,b,-b]
            z=independent(y,total=True)
            out=examine(y,z)
            self.assertTrue(out['linear']['class4'])
            self.assertTrue(out['binary']['direction4'])
            self.assertEqual(out['early']['correct'],4)
            self.assertEqual(out['late']['correct'],4)
            self.assertEqual(out['late']['reverses'],0)
            self.assertEqual(out['interaction']['hits'],0)
            self.assertTrue(submit(y,contrast_rows(z[:,1:]))['both'])

    def test_unavailable_states_and_tokens(self):
        t=GOOD.copy()
        t[0,0]=np.nan
        v=examine([1,0,1,1],t)
        self.assertEqual(v['binary']['switches'],0)
        self.assertEqual(v['binary']['better'],0)
        self.assertFalse(v['native']['xor4'])
        self.assertEqual(submit([1,0,1,1],t)['unknown'],2)
        t[1,2]=np.nan
        self.assertFalse(examine(Y,t)['center']['find4'])
        # One unavailable entry invalidates its row and its distinct column.
        self.assertEqual(submit(Y,t)['selected'],[-1,-1,3,2])

    def test_missing_and_invalid_shape(self):
        with self.assertRaises(ValueError):
            contrast_rows(np.zeros((1,5)))
        with self.assertRaises(ValueError):
            decompose(np.full((4,4),np.inf))
        with self.assertRaises(ValueError):
            residual(np.full((4,5),1.e9))

    def test_reference_excludes_person_and_pixel(self):
        self_pr=('two',list('xxxx'),None,None)
        for group in [[self_pr], [HISTORY,HISTORY], [('one',list('abcx'),Y,GOOD)],
                      [('one',list('abcd'),[1,1,1,1],GOOD)],
                      [('one',list('abcd'),Y,GOOD*np.nan)]]:
            with self.assertRaises(ValueError):
                PairReference(group,exclude='two',target_ids=['x'])
        c=PairReference([self_pr,HISTORY],exclude='two',target_ids=['x'])
        self.assertEqual(c.groups,1)
        self.assertEqual(c.people,('one',))
        for mode in ('mean','center','scale','independent'):
            s=c.apply(GOOD+BIAS,mode=mode)
            self.assertTrue(submit(Y,s)['full'])
            for i in range(4):
                np.testing.assert_array_equal(s[i:i+1],c.apply((GOOD+BIAS)[i:i+1],mode=mode))
        with self.assertRaises(ValueError):
            c.apply(GOOD,mode='bad')

    def test_inverted_old_scores_cannot_be_trusted(self):
        c=PairReference([('one',list('abcd'),Y,-GOOD)],exclude='two',target_ids=['z'])
        for mode in ('center','scale','independent'):
            t=c.apply(GOOD,mode=mode)
            self.assertFalse(np.isfinite(t).any())
            self.assertEqual(submit(Y,t)['n'],0)

    def test_tied_reference_cannot_silently_issue(self):
        r=submit(Y,np.zeros_like(GOOD))
        self.assertEqual(r['selected'],[-1]*4)
        self.assertEqual(r['n'],0)
        r=submit(Y,GOOD+BIAS)
        self.assertLess(r['n'],4)
        self.assertFalse(r['full'])
        self.assertEqual(r['hit']+r['wrong']+r['unknown'],r['n'])
