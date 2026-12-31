import math
import unittest
from causal_branches import compile_paths, targets, log_likelihoods, difference


def item(key, ids, labels=1):
    # One global axis and two coordinates mimicking a 2x2 image.
    n = len(ids)-1
    return key, ids, labels, (tuple(range(n)), tuple(i//2 for i in range(n)), tuple(i%2 for i in range(n)))


def inputs():
    return [item('a',[0,3,5,6,7],2), item('b',[0,3,5,8,9],2), item('c',[0,3,5,8,9,3],3),
            item('other',[0,3,4,1,5],1), item('alias',[0,3,5,6,7],1)]


class TestBranches(unittest.TestCase):
    def test_path(self):
        d = compile_paths(inputs())
        self.assertEqual(d.ids,(0,3,5,6,8,9,4,1))
        self.assertEqual(d.parents,(-1,0,1,2,2,4,1,6))
        self.assertEqual(d.leaves['c'].rows,(2,4,5))
        self.assertEqual(d.leaves['b'].rows,(2,4))
        self.assertEqual(d.leaves['c'].labels,(8,9,3))
        self.assertEqual(d.query_rows(),(2,3,4,5,7))
        self.assertEqual(targets(d)['other'],((4,),(5,)))
        self.assertEqual(d.ancestors(4),[0,1,2,4])
        self.assertFalse(d.visible()[7][2])
        self.assertEqual(d.bill()['independent'],21)
        self.assertEqual(d.bill()['packed'],8)
        for tag, ids, n, ax in inputs():
            p = d.leaves[tag].path
            self.assertEqual(tuple(d.ids[i] for i in p),tuple(ids[:-1]))
            self.assertEqual(tuple(tuple(q[i] for i in p) for q in d.axes),ax)
            for ix,k in enumerate(p):
                self.assertEqual([j for j,x in enumerate(d.visible()[k]) if x],list(p[:ix+1]))

    def test_branches_follow_actual_history(self):
        d = compile_paths([item(0,[2,3,1,2,5]),item(1,[2,3,0,2,5])])
        self.assertNotEqual(d.leaves[0].rows,d.leaves[1].rows)
        self.assertEqual(len(d.ids),6)
        self.assertEqual(len(d.query_rows()),2)
        for i in (-1,6,False,1.1):
            with self.assertRaises(IndexError): d.ancestors(i)

    def test_errors(self):
        for bad in [[],[item('a',[1,2])]*2,[item('a',[1])],[item('a',[1,2,3],0)],
                    [item('a',[1,2]),item('b',[2,3])],[item('a',[1,True])],
                    [('a',[1,2],1,())],[('a',[1,2],1,((1,2),))],
                    [item('a',[0,1]),('b',[0,3],1,((0,),(0,),(1,)))],
                    [item('a',[0,1]),('b',[0,3],1,((0,),))]]:
            with self.assertRaises(ValueError): compile_paths(bad)
        with self.assertRaises(ValueError): compile_paths(inputs(),limit=7)
        with self.assertRaises(ValueError): compile_paths(inputs(),limit=0)

    def test_metrics(self):
        for x,t in [('sum',-4),('first',4),('mean',.5)]:
            self.assertEqual(difference([-1,-8],[-5],reduction=x),t)
        for bad in ([],[False],[math.inf],[math.nan]):
            with self.assertRaises(ValueError): difference(bad,[-5])

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None,'PyTorch optional')
class TestAttention(unittest.TestCase):
    def test_attention_and_likelihood(self):
        g = torch.Generator().manual_seed(1234)
        embed = torch.randn(12,8,generator=g,dtype=torch.float64)*.2
        head = torch.randn(8,12,generator=g,dtype=torch.float64)
        def net(tokens,axes,allowed):
            h = embed[list(tokens)]+torch.as_tensor(axes,dtype=embed.dtype).T.sum(1,True)/8
            for _ in range(4):
                q=h[None,None]
                y=torch.nn.functional.scaled_dot_product_attention(q,q,q,attn_mask=allowed,is_causal=allowed is None)
                h = (h+.5*y[0,0]).tanh()
            return h @ head
        for altered in [inputs(),inputs()[::-1],[*inputs(),item('x',[0,3,5,6,2,0,7,2],4)]]:
            d=compile_paths(altered)
            logits=net(d.ids,d.axes,torch.tensor(d.visible()))
            packed=log_likelihoods(logits[list(d.query_rows())][None],d)
            for k,x,n,ax in altered:
                alone=net(x[:-1],ax,None)
                torch.testing.assert_close(logits[list(d.leaves[k].path)],alone,atol=1.e-12,rtol=0.)
                ref=alone[-n:].float().log_softmax(-1)[range(n),x[-n:]]
                torch.testing.assert_close(packed[k][0],ref,atol=1.e-6,rtol=0.)

    def test_bad_logits(self):
        d=compile_paths(inputs())
        for x in [torch.randn(1,2),torch.randn(1,5,3),torch.randn(0,5,12),
                  torch.full((1,5,10),float('nan')),torch.zeros(1,5,12,dtype=torch.int)]:
            with self.assertRaises(ValueError):log_likelihoods(x,d)


if __name__=='__main__':
    unittest.main()
