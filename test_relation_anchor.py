from unittest import TestCase
import numpy as np

from joint_look import Schedule
from relation_anchor import Anchors, choose, _projection
from target_revisit import proximity


def pose(n=7):
    q = np.zeros((n,17,2))
    q[:,0] = [300,120]
    q[:,1:5] = [[290,110],[310,110],[276,121],[324,121]]
    q[:,5:7] = [[260,160],[340,160]]
    q[:,11:13] = [[270,260],[330,260]]
    q[:,7] = [250,152]
    q[:,8] = [360,196]
    q[:,9] = np.column_stack([np.linspace(275,301,n),np.linspace(127,151,n)])
    q[:,10] = [389,236]
    q[:,13:] = [300,301]
    return q


def geometry(a=None,missing=()):
    if a is None:
        a = pose()
    b = a.copy()
    b[:,9:11,1] -= 6
    s = Schedule.from_poses(a,b,[a,b],list(range(len(a))),[0,0,0,0,0,1,1],missing=missing)
    return Anchors(s,np.stack([a,b],1))


class Transfer(TestCase):
    def test_base_matches_production(self):
        x = np.random.default_rng(2027).uniform(50,550,(64,17,2))
        d,body = _projection(x[:,None])
        dist = np.linalg.norm(d[:,0],axis=-1).min((1,2))
        np.testing.assert_allclose(dist,proximity(x)[0],rtol=1.e-10)
        self.assertEqual(body.shape,(64,1,17,2))

    def test_update_does_not_confirm(self):
        a = geometry()
        v,s = a.transfer(0,[0,0,0,1])
        self.assertGreater(float(s[1]),0.)
        self.assertEqual(s[5:].tolist(),[0,0])
        self.assertGreater(np.max(abs(v[1]-a.average[1])),1.e-6)
        for v in ([0,0,0,0],[.5,0,.5,0],[.06,.08,.2,.1]):
            estimate,signal = a.transfer(0,v)
            np.testing.assert_array_equal(estimate,a.average)
            self.assertFalse(signal.any())
        self.assertNotIn('answers',choose(a,('A','D'),lambda i:[0,0,0,1]))

    def test_fixed_first_and_one_call_per_visit(self):
        a = geometry()
        log = []
        def read(i):
            self.assertNotIn(i,log)
            log.append(i)
            return [0,0,0,1] if len(log)==1 else None
        first = choose(a,('B',),read)
        self.assertEqual(first['used'],4)
        self.assertEqual(first['attempted'],log)
        second = choose(a,('D',),lambda _:None)
        self.assertEqual(first['attempted'][0],second['attempted'][0])
        self.assertEqual(first['visits'][0]['strongest_before'],[0]*4)
        self.assertEqual(first['visits'][1]['strongest_before'],[0,0,0,1])
        self.assertEqual(first['visits'][0]['mass'],0.)
        self.assertEqual(second['visits'][1]['mass'],0.)

    def test_attention_is_local_and_nonpersistent(self):
        a=geometry()
        def f(code):
            return choose(a,(code,),lambda _:[.8,.1,.05,0.])
        result=f('B')
        f('A')
        self.assertEqual(result,f('B'))
        self.assertFalse(a.average.flags.writeable)
        with self.assertRaises(ValueError):
            a.delta[0]=0

    def test_translation_scale_and_arm_symmetry(self):
        a = pose()
        b = a.copy()
        for i,j in [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12)]:
            b[:,[i,j]] = a[:,[j,i]]
        g0,g1 = geometry(a),geometry(b+[67,29])
        z0,z1 = [g.transfer(1,[0,0,1,0]) for g in (g0,g1)]
        for x,y in zip(z0,z1):
            np.testing.assert_allclose(x,y)
        d0,_ = _projection(a[:,None])
        d1,_ = _projection(1.7*a[:,None]+11.)
        np.testing.assert_allclose(d0,d1,atol=1.e-12)

    def test_missing_and_order_guard(self):
        a = geometry(missing=(0,3))
        self.assertFalse(a.transfer(3,[0,0,0,1])[1].any())
        self.assertEqual(a.transfer(2,[1,0,0,0])[1][0],0.)
        two = np.stack([pose(),pose()],1)
        with self.assertRaises(ValueError):
            Anchors(a.plan,two)
        for w in ([1.,.1,0,0],[-1.,0,0,0],[0,0,np.nan,0],[0,1]):
            with self.assertRaises(ValueError):
                a.transfer(3,w)
        for codes in [('B','B'),('Q',),(),('A','B','C')]:
            with self.assertRaises(ValueError):
                choose(a,codes,lambda _:None)
        for n in [0,5,True,-1]:
            with self.assertRaises(ValueError):
                choose(a,('D',),lambda _:None,budget=n)
