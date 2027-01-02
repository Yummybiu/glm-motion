from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from stacked_reader import High, Low, Rows, Stacked, regroup
from personal_reader import unpack,key


class GroupTests(unittest.TestCase):
    def test_inverse(self):
        for count in (1,2,7,16):
            raw=[[i+1,0.,32]for i in range(2*count)]
            out=regroup(raw,2,count)
            self.assertEqual([r[1][0]for r in out],list(range(count+1,2*count+1)))
            self.assertEqual([r[0][0]for r in out],list(range(1,count+1)))
            raw[0][0]=-3
            self.assertEqual(out[0][0][0],1)

    def test_bad_rows(self):
        for h in ([[0.,0.,32]],[[0.,0.,32]]*4,[],[[1,2,32]]*2,[[1,0,33]]*2,
                  [[0.,0.,-1]]*2,[[float('nan'),1,33]]*2,[[1.,0.,True]]*2):
            with self.assertRaises(ValueError):
                regroup(h,2,1)
        raw=[[1,1,77],[3,3,33]]
        self.assertEqual(regroup(raw,2,1),[raw])
        for p,n in [(False,2),(2,True),(-1,-2),(0,0)]:
            with self.assertRaises(ValueError):
                regroup(raw,p,n)

    def test_invalid_layout(self):
        e=Stacked.__new__(Stacked)
        e.reader=SimpleNamespace(model=SimpleNamespace(training=False))
        a,b='a<|begin_of_box|>','b<|begin_of_box|>'
        for side,photos,prompts in [(224,[1],(a,b)),(112,[1],(a,a)),
                                  (112,[1]*17,(a,b)),(112,[],(a,b)),
                                  (280,[1],(a,b)),(112,[1],(a,'b'))]:
            with self.assertRaises(ValueError):
                e.read(photos,side,prompts)
        e.reader.model.training=True
        with self.assertRaises(ValueError):
            e.read([1],112,(a,b))

    def test_high_binds_pixels_task_and_logical_tokens(self):
        e=High.__new__(High)
        e.cost=[];e.revision='model'
        r=[[2.,1.,32],[1.,2.,33],[1.,1.,32],[2.,1.,32]]
        def read(pics,side,text):
            self.assertEqual((len(pics),side,len(set(text))),(1,280,4))
            return [r],Rows(718,768,4,1,100,4,0,0,0)
        e.engine=SimpleNamespace(reader=SimpleNamespace(processor=None),check=True,read=read)
        img=np.zeros((280,280,3),np.uint8)
        with patch('stacked_reader._format',lambda _,x:x):
            a=e(img,'phone','action')
        self.assertEqual(unpack('model',key(img),'phone','action',a),r)
        self.assertEqual(e.cost[0]['input_tokens'],718)
        self.assertEqual(e.cost[0]['native_rows'],4)
        with self.assertRaises(ValueError):
            unpack('model',key(img),'head','action',a)
        img[0,0]=1
        with self.assertRaises(ValueError):
            unpack('model',key(img),'phone','action',a)

    def test_two_wrists_across_chunk_boundary(self):
        sample=np.zeros((112,112,3),np.uint8)
        e=Low.__new__(Low);e.check=False
        e.reader=SimpleNamespace(processor=None)
        e.lookup=lambda k,t:(sample+t,sample+t+8)
        e.cost=[]
        def read(photos,side,text):
            self.assertEqual((side,text),(112,('a','b')))
            a=[[p.getpixel((0,0))[0],0.,32]for p in photos]
            return [[z,[0.,1.,33]]for z in a],Rows(128*len(a),128*len(a),2,len(a),16*len(a),0,0,0,0.)
        e.engine=SimpleNamespace(read=read)
        with patch('stacked_reader.prompt_text',lambda p,q,flag:'b'if flag else 'a'):
            r=e([('same',i)for i in range(9)],'phone')
        self.assertEqual([v.images for v in e.cost],[16,2])
        self.assertEqual(r[8][2][1][0],[16,0.,32])
        self.assertEqual(sum(v.tied for v in e.cost),1)
        self.assertEqual(r[1][2][0][0],[1,0.,32])


if __name__=='__main__':
    unittest.main()
