from unittest import TestCase
import numpy as np
from contact_residual import Comparison, Gallery, VARIANTS


def sample(seed=4):
    rng = np.random.default_rng(seed)
    signs = np.tile(np.array([[1,-1,-1,0],[-1,1,-1,-1],[-1,-1,1,-1],
                                 [-1,-1,-1,1],[-1,-1,-1,-1],[1,-1,1,-1]]), (10,1))
    owners = np.arange(len(signs))//6
    f = rng.normal(size=(len(signs),4,16)).astype(np.float32)
    return owners,signs,f


class Residual(TestCase):
    def test_explicit_actor_exclusion_precedes_centering(self):
        who,s,h = sample()
        a = Gallery(h,s,who,exclude=(3,))
        q = h[who==3].copy()
        h[who==3] *= 210.
        s[who==3] = 0
        b = Gallery(h,s,who,exclude=(3,))
        self.assertFalse((b.actors==3).any())
        np.testing.assert_array_equal(a.baseline,b.baseline)
        np.testing.assert_array_equal(a.compare(q,person=3).rival,b.compare(q,person=3).rival)

    def test_same_photo_and_common_word_offsets_cancel(self):
        who,s,h = sample()
        rng = np.random.default_rng(56)
        content = rng.normal(size=(len(h),1,16)).astype(np.float32)
        words = rng.normal(size=(1,4,16)).astype(np.float32)
        changed = h+words+content
        a = Gallery(h,s,who,exclude=(0,7))
        b = Gallery(changed,s,who,exclude=(0,7))
        original = a.compare(h[:6],person=0)
        updated = b.compare(changed[:6],person=0)
        np.testing.assert_allclose(original.rival,updated.rival,atol=2.e-6)
        np.testing.assert_allclose(original.all,updated.all,atol=2.e-6)
        direct = b.compare(changed[:6],person=0,variant='direct')
        self.assertGreater(np.max(abs(direct.all-original.all)),1.e-2)

    def test_multilabel_and_unknown(self):
        who,s,h = sample()
        g = Gallery(h,s,who,exclude=(0,))
        for c in range(4):
            pos,neg,bg,rival = g.groups(c)
            self.assertFalse((neg&pos).any())
            self.assertFalse((bg&rival).any())
            self.assertFalse((g.signs[neg,c]==0).any())
            self.assertFalse(np.any((bg|rival)&~neg))
        self.assertTrue((g.groups(0)[0]&g.groups(2)[0]).any())
        self.assertFalse(g.groups(3)[1][0])
        self.assertFalse(g.groups(3)[0][0])

    def test_brute_force_cosine(self):
        who,s,h = sample()
        g = Gallery(h,s,who,exclude=(0,))
        pred = g.compare(h[:2],person=0)
        unit = lambda y:y/np.linalg.norm(y,axis=1,keepdims=True)
        for j in range(4):
            project = lambda x:unit(x[:,j]-x.mean(1)-g.baseline[j])
            sim = project(h[:2])@project(h[who!=0]).T
            knn = lambda m:np.sort(sim[:,m],axis=1)[:,-3:].mean(1)
            pos,neg,bg,riv = g.groups(j)
            for x,m in zip((pred.all,pred.background,pred.rival),(neg,bg,riv)):
                np.testing.assert_allclose(x[:,j],knn(pos)-knn(m),atol=2.e-6)
        self.assertTrue(np.all(pred.conservative()>=pred.all-1.e-6))

    def test_wrong_question_and_average(self):
        who,s,h = sample()
        g = Gallery(h,s,who,exclude=[4])
        q = h[who==4]
        for variant in VARIANTS:
            if variant!='image':
                pred = g.compare(q,person=4,variant=variant)
                self.assertEqual(pred.rival.shape,(len(q),4))
        direct = g.compare(np.roll(q,-1,1),person=4,variant='direct')
        cross = g.compare(q,person=4,variant='cross')
        np.testing.assert_array_equal(direct.all,cross.all)
        a = Gallery(h.mean(1),s,who,exclude=(4,))
        np.testing.assert_allclose(a.compare(q.mean(1),person=4,variant='image').all,
            g.compare(q,person=4,variant='average').all,atol=1.e-5)

    def test_refuse_sparse_and_unsafe_input(self):
        who,s,h = sample()
        g = Gallery(h,s,who,exclude=(0,))
        for wrong in (False,3,-1,10):
            with self.assertRaises(ValueError):
                g.compare(h[:2],person=wrong)
        for wrong in (h[:0],h[:,0],h[:,:3],h.astype(int),np.full_like(h,np.nan),h[:,:,:2]):
            with self.assertRaises(ValueError):
                g.compare(wrong,person=0)
        with self.assertRaises(ValueError):
            Gallery(h,s,who,exclude=())
        with self.assertRaises(ValueError):
            Gallery(h,np.full_like(s,2),who,exclude=(0,))
        with self.assertRaises(ValueError):
            Gallery(h,np.zeros_like(s),who,exclude=(0,)).compare(h[:2],person=0)
        with self.assertRaises(ValueError):
            Comparison(h[:,0],h[:,0],h[:,0])
        with self.assertRaises(ValueError):
            Gallery(h,s,who,exclude=(0,),neighbors=True)

    def test_half_and_float(self):
        who,s,h = sample()
        a = h.astype(np.float16)
        with np.errstate(over='raise',invalid='raise'):
            ref = Gallery(a,s,who,exclude=(0,))
            first = ref.compare(a[:1],person=0)
            second = ref.compare(a[:1].astype(float),person=0)
            np.testing.assert_array_equal(first.all,second.all)
