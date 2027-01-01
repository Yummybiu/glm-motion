import unittest

import numpy as np

from visual_reference import calibrate


class GalleryTests(unittest.TestCase):
    def setUp(self):
        # Four old actors with all three relevant states and one held-out actor.
        people=['a','b','c','d','e']
        self.owners=[p for p in people for _ in range(9)]
        target=np.zeros(len(self.owners),bool)
        target[-9:]=True
        self.key=list(map(str,range(len(target))))
        lab=np.tile(np.repeat([[-1,-1],[1,-1],[1,1]],3,axis=0),(5,1))
        z=lab.astype(float)
        self.grid=[tuple(np.outer(z[:,i],z[~target,i]) for i in (0,1))]
        lab[target]=0
        self.data=[self.grid,self.owners,self.key,lab,target,np.ones(len(target),bool),
                   'visible','contact']

    def run_scoring(self,**kwargs):
        return calibrate(*self.data,**kwargs)

    def test_simple(self):
        p,q,folds=self.run_scoring(conditioned=True)
        self.assertEqual(len(folds),1)
        self.assertEqual(len(folds[0].lookup),36)
        self.assertEqual(folds[0].local_fallbacks,0)
        self.assertEqual(folds[0].template.second.neg,12)
        self.assertEqual(folds[0].template.first.neg,12)
        self.assertEqual(folds[0].template.first.unit,2.)
        np.testing.assert_equal(q[-9:],self.data[3][:9])
        self.assertTrue(np.isnan(p[:-9]).all())

    def test_gallery_and_calibration_fold(self):
        self.owners[-9:]=['b']*9
        raw,scaled,folds=self.run_scoring()
        for d in self.grid[0]:
            d[:,9:18]=-111.
            d[9:18]=192.
        self.data[3][9:18]*=-1
        other,after,config=self.run_scoring()
        self.assertEqual(config,folds)
        self.assertTrue(all(self.owners[i]!='b' for i in folds[0].lookup))
        np.testing.assert_equal(raw,other)
        np.testing.assert_equal(scaled,after)

    def test_old_actors_cannot_find_themselves(self):
        raw,scaled,folds=self.run_scoring()
        for d in self.grid[0]:
            for i in range(0,36,9):
                d[i:i+9,i:i+9]=-301.
        self.assertEqual(self.run_scoring()[2],folds)

    def test_missing_and_small(self):
        self.data[5][4:36]=False
        self.data[5][-1]=False
        raw,scaled,folds=self.run_scoring(conditioned=True)
        self.assertTrue(folds[0].target_fallback)
        self.assertEqual(folds[0].local_fallbacks,4)
        self.assertTrue(np.isnan(raw).all())
        self.assertTrue(np.isnan(scaled).all())

    def test_old_label_and_shape(self):
        self.data[3][-1]=1
        with self.assertRaises(ValueError):self.run_scoring()
        self.data[3][-1]=0
        self.key[-1]=self.key[0]
        with self.assertRaises(ValueError):self.run_scoring()
        self.key[-1]='unique'
        self.data[0]=[np.zeros((2,12,10))]
        with self.assertRaises(ValueError):self.run_scoring()

    def test_reorder(self):
        raw,scaled,a=self.run_scoring()
        idx=np.random.default_rng(42).permutation(len(self.key))
        target=self.data[4][idx]
        cols=idx[~target]
        b,c,q=calibrate([tuple(x[idx][:,cols] for x in self.grid[0])],
                [self.owners[i]for i in idx],[self.key[i]for i in idx],self.data[3][idx],
                target,self.data[5][idx],'visible','contact')
        np.testing.assert_equal(b,raw[idx])
        np.testing.assert_equal(c,scaled[idx])
        self.assertEqual(q[0].template,a[0].template)

    def test_channel(self):
        self.data[0]=[self.grid[0],tuple(-d for d in self.grid[0])]
        raw,scaled,values=self.run_scoring()
        self.assertTrue(values[0].template.second.fallback)
        np.testing.assert_equal(raw[-9:],0.)
        np.testing.assert_equal(scaled,raw)

    def test_role(self):
        self.data[-2:]=['whole','hold']
        with self.assertRaises(ValueError):self.run_scoring()

    def test_missing_label(self):
        self.data[3][:,1]=0
        raw,scaled,folds=self.run_scoring()
        self.assertTrue(np.isnan(raw[:,1]).all() and np.isnan(scaled[:,1]).all())
        self.assertTrue(np.isfinite(scaled[-9:,0]).all())
        self.assertTrue(folds[0].template.second.fallback)

    def test_controls(self):
        for opt in ({'k':True},{'k':0},{'conditioned':1}):
            with self.assertRaises(ValueError):self.run_scoring(**opt)
        self.grid[0][0][0,0]=float('inf')
        with self.assertRaises(ValueError):self.run_scoring()


if __name__=='__main__':
    unittest.main()
