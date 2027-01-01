from unittest import TestCase
import numpy as np

from wrist_pair import Decision, prompts
import wrist_pair_reader as wp
import wrist_routes as routes


def seq():
    return [17] * 8 + [12] * 100 + [45] * 3 + [12] * 100 + [19] * 25 + [151361]


def pair(a,b):
    return np.array([[a,0,32 if a>0 else 33], [0,a,33 if a>0 else 32],
                     [b,0,32 if b>0 else 33], [0,b,33 if b>0 else 32]],float)


class Comparison(TestCase):
    def test_native_base(self):
        for i in range(2):
            for j in range(2):
                prompt = routes.question('base',i,j)
                self.assertEqual(prompt[-1]['text'], dict(prompts(True))['hold'+str(i)+str(j)])
                for key in routes.NATIVE:
                    q = routes.question(key,i,j)
                    self.assertEqual(sum(r['type']=='image' for r in q),2)
                x = routes.question('marked',i,j)
                y = routes.question('reversed_mark',1-i,j)
                self.assertEqual(x,y)
                self.assertIn('这是要判断的目标',x[2*i]['text'])
                self.assertNotIn('这是要判断的目标',x[2*(1-i)]['text'])

    def test_layout(self):
        z = routes.Layout.parse(seq(),12)
        self.assertEqual((z.left,z.right,z.span), (8,111,100))
        for s in (seq()[1:-1], seq()[:112]+seq()[113:], seq()+[9],
                  seq()[:9]+[4]+seq()[9:], [True]+seq()):
            with self.assertRaises(ValueError):
                routes.Layout.parse(s,12)

    def test_causal_edges(self):
        z = routes.Layout.parse(seq(),12)
        for t in (0,1):
            for mode in routes.ROUTES:
                ref,m = z.matrices(t,mode)
                self.assertTrue(np.all(np.diag(m)==0))
                self.assertTrue(np.all(np.isneginf(m[np.triu_indices(len(m),1)])))
                self.assertFalse(np.isnan(m).any())
                self.assertTrue(np.all(m<=ref))
                self.assertTrue(np.all(m[:,0]==0))
                a,b = (8,111) if t==0 else (111,8)
                if mode=='causal':
                    np.testing.assert_array_equal(m,ref)
                elif mode=='no_target':
                    self.assertTrue(np.all(np.isneginf(m[-1,a:a+100])))
                    self.assertTrue(np.all(m[-1,b:b+100]==0))
                else:
                    self.assertTrue(np.all(m[-1,b:b+100]<0))
                    self.assertTrue(np.all(m[-1,a:a+100]==0))
                    lo = dict(last=len(m)-1,after=211).get(mode,b+100)
                    self.assertEqual(int((m!=ref).sum()),(len(m)-lo)*100)
                    if mode=='quarter':
                        np.testing.assert_allclose(np.exp(m[-1,b:b+100]),.25)
                    if mode=='sixteenth':
                        np.testing.assert_allclose(np.exp(m[-1,b:b+100]),1/16)

    def test_window(self):
        used = [i for k in ('early','middle','late') for i in routes.window(k)]
        self.assertEqual(used, list(routes.window('causal')))
        self.assertEqual(len(routes.window('last')), 40)
        with self.assertRaises(ValueError):
            routes.window('other')

    def test_physical(self):
        a,b = pair(3,-2),pair(-3,1)
        self.assertEqual(wp.physical(a,b), (Decision(3,1),Decision(-2,-3)))
        self.assertEqual(wp.physical(b,a), (Decision(-3,-2),Decision(1,3)))
        b[0,2]=71
        self.assertIsNone(wp.physical(a,b)[1])
        self.assertIsNotNone(wp.physical(a,b)[0])
        b[0,2]=32
        with self.assertRaises(ValueError):
            wp.physical(a,b)
        with self.assertRaises(ValueError):
            wp.physical(a[:,1:],b)

    def test_pixels(self):
        wp._images(np.zeros((1,2,280,280,3),np.uint8))
        for shape in ((2,280,280,3),(0,2,280,280,3),(1,3,280,280,3),(1,2,280,280,1)):
            with self.assertRaises(ValueError):
                wp._images(np.zeros(shape,np.uint8))

    def test_hooks_always_removed(self):
        class Fake:
            def __init__(self):self.hooks=[]
            def register_forward_pre_hook(self,f,**kw):
                self.hooks.append(f)
                class Release:
                    def remove(s):self.hooks.remove(f)
                return Release()
        layers = [Fake() for _ in range(40)]
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            with routes.route(layers,None,None,'causal'):
                self.assertTrue(all(len(x.hooks)==1 for x in layers))
                raise RuntimeError('interrupted')
        self.assertFalse(any(x.hooks for x in layers))
        with self.assertRaisesRegex(ValueError,'missing decoder'):
            with routes.route(layers,None,None,'causal'):
                pass
        self.assertFalse(any(x.hooks for x in layers))
        with self.assertRaises(ValueError):
            with routes.route(layers[:1]*40,None,None,'causal'):
                pass

    def test_passes_expected_layers_with_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        class Mock(torch.nn.Module):
            def forward(self, tensor, attention_mask=None):return attention_mask
        x = torch.zeros(2,7,3)
        a,b = torch.zeros(1,1,7,7),torch.ones(1,1,7,7)
        layers = [Mock() for _ in range(40)]
        with routes.route(layers,a,b,'early'):
            for i,layer in enumerate(layers):
                self.assertIs(layer(x), b if i<10 else a)
        for layer in layers:
            self.assertIsNone(layer(x))
