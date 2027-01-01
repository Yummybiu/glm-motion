import unittest

import numpy as np

from contact_focus import (Picture, ROUTES, patch_centers, region_map, location_bias,
                           contact_bias, apply_bias, window)


def groups():
    return [[[14,14]],[[42,14]],[[14,42]],[[266,266],[14,266]]]


def sequence():
    return [1,2,151339]+[151363]*100+[151340,48,49,151361]


def picture():
    return Picture.parse(sequence(),151363,151340)


class TestContactFocus(unittest.TestCase):

    def test_cells(self):
        c=patch_centers()
        self.assertEqual(c.shape,(100,2))
        np.testing.assert_array_equal(c[[0,1,10,99]],[[14,14],[42,14],[14,42],[266,266]])
        m=region_map(groups())
        self.assertEqual(m.shape,(4,100))
        self.assertTrue(np.all(m[[0,1,2,3,3],[0,1,10,90,99]]==1))
        self.assertAlmostEqual(m[0,1],np.exp(-.5))
        self.assertAlmostEqual(m[0,11],np.exp(-1.))

    def test_anchors_can_extend_past_edge(self):
        a=groups()
        a[0]=[[-12,13],[285,14]]
        m=region_map(a)
        self.assertLess(float(m.max(1)[0]),1.)
        self.assertEqual(int(m[0].argmax()),9)
        np.testing.assert_array_equal(m[1:],region_map(groups())[1:])

    def test_geometry_rejected(self):
        for bad in [None, "ABCD", [], groups()+groups(), [[],[],[],[]], [np.nan]*4,
                    [[[1,2,3]]]*4, [[[1,np.inf]]]*4, [[[1,1e9]]]*4,
                    [[["1","2"]]]*4]:
            with self.assertRaises((ValueError,TypeError)):
                region_map(bad)
        for bad in [[],[1,2],np.full(100,np.nan),[1.2]*100,["1"]*100]:
            with self.assertRaises(ValueError):
                location_bias(bad)

    def test_average_not_average_prediction(self):
        a=region_map(groups())[None]
        b=a[:,::-1]
        f=lambda k,s:contact_bias(a,b,k,s)
        np.testing.assert_array_equal(f("A","target"),f("D","rival"))
        np.testing.assert_array_equal(f("B","pose"),f("C","target"))
        np.testing.assert_array_equal(f("A","average"),f("D","average"))
        np.testing.assert_array_equal(f("B","native"),f("B","causal"))
        np.testing.assert_array_equal(f("C","causal"),np.zeros((1,100)))
        np.testing.assert_array_equal(f("A","late"),f("A","all"))
        np.testing.assert_array_equal(f("A","late"),f("A","target"))
        self.assertEqual(int(f("A","suppress").argmin()),0)
        self.assertEqual(int(f("A","target").argmax()),0)
        self.assertFalse(np.allclose(f("A","target"),f("A","average")))

    def test_unmatched_maps(self):
        a=region_map(groups())[None]
        for x,y,r,m in [(a,a,0,"target"),(a,a,"E","target"),(a,a,"A","bad"),
                        (a,a[0],"A","all"),(a,a*2,"C","pose"),(a,-a,"D","average")]:
            with self.assertRaises(ValueError):
                contact_bias(x,y,r,m)

    def test_mean_and_ratio(self):
        rng=np.random.default_rng(26)
        a,b=[rng.random((5,4,100))for _ in range(2)]
        for mode in ROUTES:
            for r in "ABCD":
                m=contact_bias(a,b,r,mode)
                self.assertEqual(m.shape,(5,100))
                u=np.exp(m.astype(np.float64))
                np.testing.assert_allclose(u.mean(-1),1.,rtol=2.e-6)
                self.assertTrue((u.max(1)<=4.00001*u.min(1)).all())
        np.testing.assert_allclose(location_bias(np.full(100,.53)),0.,atol=1.e-6)

    def test_sequence_and_boundaries(self):
        q=picture()
        self.assertEqual(q,Picture(107,3,104))
        self.assertEqual(q,Picture.parse(tuple(sequence()),151363,151340))
        for index,replacement in [(30,13),(103,3),(105,151340),(105,151363),(106,5),(0,-2)]:
            seq=sequence()
            seq[index]=replacement
            with self.assertRaises(ValueError):
                Picture.parse(seq,151363,151340)
        for coords in [(102,1,102),(250,1,101),(105,0,101),(400,1,1.5),(500000,2,115)]:
            with self.assertRaises(ValueError):
                Picture(*coords)

    def test_attention_scope(self):
        a=region_map(groups())
        z=location_bias(a)
        p=picture()
        original,changed=p.matrices(z)
        self.assertEqual(original.shape,(1,1,p.length,p.length))
        self.assertEqual(changed.shape,(4,1,p.length,p.length))
        for i in range(len(changed)):
            h=changed[i,0].copy()
            mask=np.broadcast_to(z[i],(3,100))
            np.testing.assert_array_equal(h[p.text:,3:103],mask)
            h[p.text:,3:103]=0
            np.testing.assert_array_equal(h,original[0,0])
        self.assertTrue(np.array_equal(np.isneginf(original[0,0]),np.triu(np.ones((107,107)),1)>0))
        for arr in [np.ones((2,100)),np.ones((1,1)),np.zeros((2,100),int),
                    np.full((2,100),np.inf),np.zeros((300,100))]:
            with self.assertRaises(ValueError):
                p.matrices(arr)

    def test_hook_cleanup_and_order(self):
        import types
        class Hook:
            def register_forward_pre_hook(self,f,with_kwargs):
                self.f=f
                return self
            def remove(self):
                del self.f
        layers=[Hook() for _ in range(40)]
        x=types.SimpleNamespace(ndim=3,shape=(2,107,9),device="cpu",dtype="float")
        masks=[types.SimpleNamespace(ndim=4,shape=(n,1,107,107),device="cpu",dtype="float") for n in (1,2)]
        for route in ROUTES[1:]:
            with apply_bias(layers,masks,route):
                for i,layer in enumerate(layers):
                    args,kw=layer.f(layer,(x,),dict(use_cache=False,other=True))
                    self.assertIs(args[0],x)
                    self.assertTrue(kw["other"])
                    self.assertIs(kw["attention_mask"],masks[i in window(route)])
            self.assertFalse(any(hasattr(t,"f")for t in layers))
        for which,kw in [(3,{}),(0,dict(use_cache=True)),(0,dict(past_key_values=[])),(0,{})]:
            with self.assertRaises(ValueError):
                with apply_bias(layers,masks,"target"):
                    layers[which].f(layers[which],(x,),kw)
            self.assertFalse(any(hasattr(t,"f")for t in layers))
        with self.assertRaises(ValueError):
            with apply_bias([layers[0]]*40,masks,"all"):
                pass
        self.assertEqual(list(window("late")),list(range(30,40)))
        self.assertEqual(list(window("target")),list(range(30)))
        self.assertEqual(list(window("all")),list(range(40)))
        with self.assertRaises(ValueError):
            window("native")
