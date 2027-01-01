import unittest
import numpy as np
from moment_pair import Blocks,STATES,MODES,restrict,options,content,align,superpose
from wrist_routes import Layout


def rows(k):
    z=np.zeros((6,5))
    for j in range(6):
        label=int(k in (0,3)) if j<2 else k
        at=options(j).index(label)
        z[j,at]=j+1
        z[j,4]=32+at
    return z


class PairChecks(unittest.TestCase):
    def test_orders(self):
        for k,r in enumerate(STATES):
            binary,grid=align(np.array([rows(k)]))
            self.assertEqual(binary[0]>0,r[0]!=r[1])
            self.assertEqual(int(grid.argmax()),k)
            self.assertAlmostEqual(grid.sum(),0.)
            reverse=align(np.array([rows(STATES.index(r[::-1]))]),swap=True)
            np.testing.assert_equal(reverse[0],binary)
            np.testing.assert_equal(reverse[1],grid)

    def test_orthogonal_questions(self):
        pictures=np.stack([rows(i)for i in range(4)])
        a,b=align(pictures)
        self.assertTrue(np.all(np.sign(a)==[-1,1,1,-1]))
        self.assertTrue(np.all(np.argmax(b,axis=0)==np.arange(4)))
        for j in range(4):
            yes,s=superpose(*STATES[j])
            self.assertEqual(np.sign(yes),np.sign(a[j]))
            self.assertEqual(np.argmax(s),j)
        self.assertEqual(superpose(0,5)[0],0)
        with self.assertRaises(ValueError):superpose(True,False)

    def test_missing_no_invention(self):
        a,b=rows(1),rows(3)
        a[1,4]=111
        b[4,4]=100
        x,y=align(np.stack((a,b)))
        self.assertTrue(np.isnan(x[0]) and np.isfinite(y[0]).all())
        self.assertTrue(np.isnan(y[1]).all() and np.isfinite(x[1]))
        a[4,4]=33
        a[4,1]=-3
        with self.assertRaises(ValueError):align(a[None])
        with self.assertRaises(ValueError):align(a[:,1:][None])
        with self.assertRaises(ValueError):align(np.zeros((2,6,5)),swap=1)

    def test_templates(self):
        for i in range(6):
            a=content(False,i)
            b=content(True,i)
            self.assertEqual(a[-1],b[-1])
            self.assertEqual(b[1],b[3])
            self.assertEqual([x for x in b if x['type']=='image'],a[:2])
            self.assertEqual(sorted(options(i)),list(range(2 if i<2 else 4)))
        for bad in (True,-1,None,6):
            with self.assertRaises(ValueError):content(True,bad)
        self.assertEqual(len(set(options(k)for k in range(6))),6)

    def test_caption(self):
        t=[2,8]+[9]*100+[10,31,32,8]+[9]*100+[10,31,32,14,151361]
        b=Blocks.locate(t,9,(31,32))
        self.assertEqual(b,Blocks(Layout(len(t),2,106),209))
        t[103]=33
        with self.assertRaises(ValueError):Blocks.locate(t,9,(31,32))
        with self.assertRaises(ValueError):Blocks(Layout(220,2,106),201)

    def test_routes(self):
        b=Blocks(Layout(392,5,148),290)
        for tag in MODES[2:]:
            a,c=b.matrices(tag)
            self.assertTrue(np.array_equal(a,np.triu(np.full_like(a,-np.inf),1)))
            self.assertTrue(np.all(np.diag(c)==0))
            self.assertTrue(np.all(c<=a))
            if tag=='causal':np.testing.assert_equal(a,c)
            if tag.startswith('drop'):
                i=5 if tag=='drop1' else 148
                self.assertTrue(np.isneginf(c[i+100:,i:i+100]).all())
                self.assertEqual(np.count_nonzero(c!=a),(392-i-100)*100)
            elif tag!='causal':
                self.assertEqual(np.isneginf(c[208,16]),tag in ('split','relay'))
                self.assertEqual(np.isneginf(c[391,149]),tag in ('local','relay'))
                self.assertEqual(c[144,10],0.)
                self.assertEqual(c[260,160],0.)
                self.assertEqual(c[391,144],0.)
                self.assertEqual(c[391,260],0.)

    def test_unhook(self):
        class Fake:
            def register_forward_pre_hook(self,f,*,with_kwargs):
                self.fn=f
                return self
            def remove(self):
                self.fn=None
        layers=[Fake()for _ in range(40)]
        with self.assertRaisesRegex(RuntimeError,'injected'):
            with restrict(layers,(None,None),'relay'):
                raise RuntimeError('injected')
        self.assertTrue(all(x.fn is None for x in layers))
        with self.assertRaises(ValueError):
            with restrict(layers,(None,None),'relay'):
                pass
        self.assertTrue(all(x.fn is None for x in layers))
        with self.assertRaises(ValueError):
            with restrict(layers[:-1],(None,None),'relay'):
                pass

    def test_exact_layer_range(self):
        class Layer:
            def register_forward_pre_hook(self,f,*,with_kwargs):
                self.fn=f
                return self
            def remove(self):
                self.fn=None
        class Mat:
            def __init__(self,sh):
                self.shape=sh
                self.ndim=len(sh)
                self.dtype='bf16'
                self.device='test'
        layers=[Layer()for j in range(40)]
        x=Mat((2,6,9))
        m=Mat((1,1,6,6)),Mat((1,1,6,6))
        for mode in ('drop1','relay'):
            with restrict(layers,m,mode):
                for i,t in enumerate(layers):
                    _,kw=t.fn(t,(x,),{})
                    self.assertIs(kw['attention_mask'],m[int(i<30 or mode=='drop1')])
        self.assertTrue(all(t.fn is None for t in layers))
