from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
from unittest import TestCase

import numpy as np

from look_reader import ReadCache, OnDemand, common_prefix
from look_session import Look
from request_journal import signature, dumps
from test_look_session import example


def pixel(x):
    return sha256(x.tobytes()).hexdigest()


class Toy:
    revision='1'*64
    def __init__(self):
        self.seen=[]
        self.calls=[]
    def image(self,rgb):
        self.seen.append(int(rgb[0,0,0]))
        return self.seen[-1]
    def evaluate(self,n,tag):
        self.calls.append((n,tag))
        if tag=='rank':
            rows=[]
            for j in range(5):
                x=[5,4,3,2,1]
                row=x[j:]+x[:j]
                rows.append(row+[32+row.index(5)])
            return rows
        return [[5,2,0,0,0,32],[3,4,0,0,0,33]]


class ReaderTests(TestCase):
    def setUp(self):
        self.a=Toy()
        self.c=ReadCache(self.a)
        self.data=[np.full((280,280,3),j,dtype=np.uint8) for j in range(12)]
        self.keys=[pixel(v) for v in self.data]

    def test_paid(self):
        a,b=self.data[:2]
        with self.assertRaises(ValueError):
            self.c.pull(a,'A',expected=pixel(a))
        self.assertEqual(self.a.seen,[])
        x=self.c.pull(a,'rank',expected=pixel(a))
        self.assertEqual(x[0],(4.,3.,2.,1.))
        for _ in range(2):
            self.assertEqual(self.c.pull(a,'A',expected=pixel(a))[0],(3.,1.))
        self.assertEqual(self.a.seen,[0])
        self.assertEqual(self.a.calls,[(0,'rank'),(0,'A')])
        self.assertEqual(self.c.cost['binary_hits'],1)
        for tag in ('A','rank','X'):
            with self.assertRaises(ValueError):
                self.c.pull(b,tag,expected=pixel(a))
        self.assertEqual(self.a.seen,[0])

    def test_unavailable_rank_does_not_authorize_a_check(self):
        a=self.data[0]
        self.a.evaluate=lambda *v: []
        with self.assertRaises(ValueError):
            self.c.pull(a,'rank',expected=pixel(a))
        with self.assertRaises(ValueError):
            self.c.pull(a,'D',expected=pixel(a))

    def test_freshness(self):
        a=self.data[0]
        for j in (0,1,2,3,0,4):
            self.c.pull(self.data[j],'rank',expected=self.keys[j])
        self.assertEqual(self.a.seen,[0,1,2,3,4])
        self.assertEqual(self.c.cost['rank_hits'],1)
        self.c.pull(a,'B',expected=self.keys[0])
        with self.assertRaises(ValueError):
            self.c.pull(self.data[1],'A',expected=self.keys[1])
        self.a.revision='0'*64
        with self.assertRaises(ValueError):
            self.c.pull(a,'B',expected=pixel(a))
        self.c.clear()
        self.assertEqual(len(self.c._entries),0)

    def test_region_index(self):
        orig=example()
        r=orig.reel
        with tempfile.TemporaryDirectory() as path:
            f=Path(path)/'regions.npz'
            meta=dict(source=r.source,step=r.step,clock=r.clock,
                      timeline=[[x.frame-r.first,x.pts,[0,0,280],key]
                                for x,key in zip(r.rows,self.keys)])
            np.savez(f,rgb=np.stack(self.data),header=dumps(meta),checksum=signature(meta))
            reader=OnDemand(r,f,self.c)
            a=Look(orig.timeline,reader).find('A')
            self.assertEqual(len(self.a.seen),4)
            self.assertEqual(a['cost']['images'],4)
            # All rank rows are tied; no separate binary call is chargeable.
            self.assertIsNone(a['answers']['A']['index'])
            self.assertEqual(a['cost']['language_rows'],20)
            with self.assertRaises(ValueError):
                OnDemand(replace(r,source='d'*64),f,self.c)
            np.savez(f,rgb=np.stack(self.data[::-1]),header=dumps(meta),checksum=signature(meta))
            with self.assertRaises(ValueError):
                OnDemand(r,f,self.c)

    def test_prefix_and_input_validation(self):
        self.assertEqual(common_prefix([[1,2,3],[1,2,4,4],[1,2,4]]),2)
        self.assertEqual(common_prefix([[1,2],[1,2,3]]),2)
        self.assertEqual(common_prefix([[2],[1]]),0)
        for x in ([],[[]]):
            with self.assertRaises(ValueError):
                common_prefix(x)
        for n in (False,3,257):
            with self.assertRaises(ValueError):
                ReadCache(Toy(),capacity=n)
        for a in (np.zeros((1,1,3)),self.data[0].astype(float),None):
            with self.assertRaises(ValueError):
                self.c.pull(a,'rank',expected='a'*64)
