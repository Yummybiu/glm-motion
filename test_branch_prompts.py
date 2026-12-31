"""Offline checks use an artificial causal decoder, not checkpoint outputs."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import dataclasses

from branch_prompts import plan, Text, requests, join, Batch, METHODS, BYTES, SITES
try:
    import torch
except ImportError:
    torch=None


def messages():
    return [Text((j//2,bool(j%2)), tuple(ids), (tuple(range(len(ids))),)*3, (1,2))
            for j,ids in enumerate(([1,8,8,3,5,3], [1,8,8,3,4,3], [1,8,8,7,4,7,3], [1,8,8,7,4,3]))]


class API(unittest.TestCase):
    def test_requests_and_order(self):
        keys = [k for k,v in requests(['一只手握住手机','两只手相接'])]
        self.assertEqual(keys, [(0,False),(0,True),(1,False),(1,True)])
        values=dict(zip(keys,reversed(range(4))))
        self.assertEqual(join((False,True), values, 2), [[3,2],[1,0]])
        with self.assertRaises(ValueError):
            join((False,True), values, 1)
        for bad in [['', 'B'], ['一只手握住手机', ' 一只手握住手机 '], '文本', [], list('一二三四五六七八九')]:
            with self.assertRaises(ValueError):
                requests(bad)
        for o in [(),(1,),True,(False,False)]:
            with self.assertRaises(ValueError):
                requests(['看表'],o)

    def test_tree(self):
        items=messages()
        block,=plan(items,'tree')
        visible=block.visible
        self.assertEqual(block.cost['cases'],4)
        for k,u in enumerate(items):
            i=block.picks[block.indices[k]]
            ids=tuple(v for v,mask in zip(block.rows[0],visible[i])if mask)
            self.assertEqual(ids,u.ids)
        self.assertEqual(block.cost['projected'],4)
        self.assertLess(block.cost['inputs'],sum(len(x.ids) for x in items))
        extra=dataclasses.replace(items[-1],key=(9,True))
        tree,=plan(items+[extra],'tree')
        self.assertEqual(tree.indices[-2:],(tree.indices[-2],)*2)

    def test_padding(self):
        all_items=messages()
        ref={u.key:u for u in all_items}
        blocks=plan(all_items,'dense',3)
        self.assertEqual([len(g.keys) for g in blocks],[3,1])
        self.assertEqual([b.cost['inputs']for b in blocks],[21,6])
        for g in blocks:
            for row,mask,key,axes in zip(g.rows,g.visible,g.keys,g.axes):
                n=sum(mask)
                self.assertEqual(row[-n:],ref[key].ids)
                self.assertEqual(tuple(v[-n:] for v in axes),ref[key].axes)
                self.assertEqual(sum(mask[:-n]),0)
        self.assertEqual(len(plan(all_items,'serial')),4)

    def test_bad_plan(self):
        items=messages()
        for case in [dict(ids=(9,8,8,3,5,3)),dict(axes=()),dict(ids=()),dict(visual=(0,2)),
                     dict(visual=(1,1)),dict(axes=((1,2),)*3),dict(visual=(1,9)),dict(key=items[-1].key)]:
            for mode in METHODS:
                with self.assertRaises(ValueError):
                    plan([dataclasses.replace(items[0],**case),items[-1]],mode)
        for width in [0,True,5]:
            with self.assertRaises(ValueError):
                plan(items,'dense',width)
        with self.assertRaises(ValueError):
            plan(items,'bad')

    def test_masks(self):
        a,b,c,d=messages()
        bad=dataclasses.replace(b,axes=((8,7,6,5,4,3),)*3)
        with self.assertRaises(ValueError):
            plan([a,bad],'tree')


@unittest.skipUnless(torch, 'torch not installed')
class Decoder(unittest.TestCase):
    @staticmethod
    def make_bank():
        class Toy:
            training=False
            def __init__(self):
                self.model=self
            def get_input_embeddings(self):
                # BF16 features in the real storage layout. Only the first channel is used.
                return lambda ids: ids.to(torch.bfloat16)[...,None].expand(-1,-1,4096)
            def __call__(self,inputs_embeds,position_ids,attention_mask,use_cache,logits_to_keep):
                x=inputs_embeds[...,0].float()+position_ids[0]
                n=x.size(1)
                if attention_mask.ndim==4:
                    permit=(attention_mask[:,0]==0).float()
                else:
                    permit=attention_mask[:,None,:]*torch.ones(n,n).tril()
                z=(permit @ x.unsqueeze(-1)).squeeze(-1)
                t=logits_to_keep
                z=z[:,-t:] if type(t) is int else z[:,t]
                v=torch.zeros(*z.shape,34)
                v[:,:,32]=z
                v[:,:,33]=-z
                return NS(logits=v)
        tok=NS(encode=lambda s,add_special_tokens=False:[32+'AB'.index(s)])
        return NS(revision='example', bank=NS(model=Toy(),torch=torch,device='cpu',
                                             processor=NS(tokenizer=tok,image_token_id=8)))

    @staticmethod
    def message(bank,key,q):
        i, order=key
        raw=(1,)+(8,)*96+(4,)*(i+1)+(5 if order else 6,3)
        return Text(key,raw,(tuple(range(len(raw))),)*3,tuple(range(1,97)))

    @patch('branch_prompts.inspect_case', side_effect=message.__func__)
    def test_toy_shapes(self,unused):
        r=self.make_bank()
        table=torch.zeros((SITES,96,4096),dtype=torch.bfloat16)
        table[:,:,:1]=torch.arange(SITES)[:,None,None]
        b=table.view(torch.int16).numpy().tobytes()
        outputs=[]
        for mode in METHODS:
            x=Batch(r,['喝水','合掌'],mode,width=3)
            scores=x.read(b)
            outputs.append(scores)
            for i,row in enumerate(scores):
                for pol,orders in enumerate(row):
                    n=len(self.message(None,(i,pol),None).ids)
                    self.assertEqual([o[0]for o in orders],
                                     [n*(n-1)//2+1+(i+1)*4+(6-pol)+3+j*96 for j in range(SITES)])
            for f in (b'', b[:-1],bytes([255])*BYTES):
                with self.assertRaises(ValueError):
                    x.read(f)
        self.assertEqual(outputs[0],outputs[1])
        self.assertEqual(outputs[0],outputs[2])


if __name__=='__main__':
    unittest.main()
