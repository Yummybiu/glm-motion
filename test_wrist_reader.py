import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wrist_reader import WristReader


class TestTwoOrderReader(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest('tensor runtime unavailable')
        self.pair=(np.zeros((112,112,3),np.uint8),)*2
        def logits(q):
            x=torch.zeros((len(q.input_ids),36))
            x[:,32+int(q.flip)]=1
            return x
        def prep(question,flip,side,n):
            return SimpleNamespace(flip=flip,input_ids=torch.zeros(n,64))
        self.base=SimpleNamespace(torch=torch,prepare=prep,
            encode=lambda pics,side:(None,torch.zeros(len(pics),16,4096)),
            forward=lambda layout,tokens,q:logits(q),full=lambda photos,q:logits(q))

    def test_batch_and_cost(self):
        with patch('wrist_reader.BankReader',return_value=self.base):
            worker=WristReader(None,None,'stub',lambda *_:self.pair,check=True)
            tags=tuple(('c',i)for i in range(10))
            rows=worker(tags,'phone')
            self.assertEqual([x[:2]for x in rows],list(tags))
            self.assertEqual(rows[1][2],[[[1.,0.,32],[0.,1.,33]]]*2)
            self.assertEqual([v.images for v in worker.cost],[16,4])
            self.assertEqual(sum(v.prefill for v in worker.cost),10*4*64)
            self.assertEqual(sum(v.native_rows for v in worker.cost),40)
            self.assertEqual(sum(v.vision for v in worker.cost),320)
            self.assertEqual(sum(v.invalid+v.tied for v in worker.cost),0)
            for q in ([],[('c',1),('c',1)],[('c',-1)],[('c',True)]):
                with self.assertRaises(ValueError):
                    worker(q,'head')

    def test_bad_image_or_native_mismatch(self):
        with patch('wrist_reader.BankReader',return_value=self.base):
            worker=WristReader(None,None,'stub',lambda *_:self.pair[:1])
            with self.assertRaises(ValueError):
                worker([('a',2)],'head')
            checked=WristReader(None,None,'stub',lambda *_:self.pair,check=True)
            self.base.full=lambda photos,q:self.base.torch.ones((2,36))
            with self.assertRaises(ValueError):
                checked([('a',0)],'head')


if __name__=='__main__':
    unittest.main()
