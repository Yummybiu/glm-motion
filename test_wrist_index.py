from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import importlib.util
import numpy as np

import wrist_index as wi
from motion_events import Reel, Proposal, windows, PATH_SCHEMA
from motion_session import Session, Library, human
from break_plan import Goal
from request_journal import signature


def hand(a, b=None):
    if b is None:
        b = a
    return [[a,0,32 if a>0 else 33], [0,b,33 if b>0 else 32]]


def example():
    grip = [hand(x) for x in (4,4,-4,-4,-4,-4,-4,-4,-4,4,4)]
    grip[5] = hand(2,-1)
    meta = dict(schema='motion-input-v1', clip='demo', video='d.mp4', source='a'*64,
                archive='c'*64, layout='f'*64, pixels='d'*64, step=1, clock=30,
                frames=[[i*30, 128+i*30, 2] for i in range(len(grip))])
    votes = dict(grip=[[x,hand(-4)] for x in grip],
                 phone=[[hand(-3),hand(4 if i==4 else -2)] for i in range(len(grip))],
                 head=[[hand(3 if i==7 else -3),hand(-2)] for i in range(len(grip))])
    return meta, votes


class States(unittest.TestCase):
    def test_vote(self):
        self.assertEqual(wi.aligned(hand(6,2)), (4,True,False))
        self.assertEqual(wi.aligned(hand(-6,-2)), (-4,False,True))
        self.assertEqual(wi.aligned(hand(6,-2)), (2,False,False))
        self.assertEqual(wi.aligned(hand(0)), (0,False,False))
        self.assertIsNone(wi.aligned(None))
        self.assertIsNone(wi.aligned([[0,1,100],[0,2,33]]))
        for bad in ([], [hand(2)], [[1,2,32],[1,0,32]], [[float('inf'),0,32],[1,2,33]],
                    [[1,0,32.0],[0,1,33]], [[0,0,32],None]):
            with self.assertRaises(ValueError):
                wi.aligned(bad)

    def test_reduce(self):
        first = wi.aligned(hand(2))
        neg = wi.aligned(hand(-2))
        self.assertEqual(wi.reduce_hands(neg, None), (0,0,False))
        self.assertEqual(wi.reduce_hands(None, first), (2,2,False))
        self.assertEqual(wi.reduce_hands(neg,neg), (-2,0,True))
        self.assertEqual(wi.reduce_hands(first,wi.aligned(hand(14,-2))), (6,2,False))

    def test_conflict(self):
        m,v = example()
        r,s = wi.assemble(m,v,'test')
        self.assertEqual(s['suppressed'], [5])
        self.assertEqual(s['locked'], 4)
        self.assertEqual(s['inferred'], [])
        self.assertEqual(r.rows[5].held, 1)
        self.assertFalse(r.path[5])
        self.assertEqual(r.rows[6].head, -2.)
        self.assertEqual(s['disputed'],1)
        self.assertEqual(r.record()['reel']['schema'],PATH_SCHEMA)
        self.assertEqual(r,Reel.load(r.record()))
        lib = Library([r])
        for role, at in (('head',7),('phone',4)):
            p, = lib.find(Goal(role)).rows
            self.assertEqual(p.points,(1,2,at,8,9))
            self.assertEqual(p.test(Goal(role,'ge',1)),'review')
            self.assertEqual(p.test(Goal(role,'lt',20)),'review')
            self.assertEqual(p.as_dict()['disputed_grips'][0]['frame'],150)
            self.assertEqual(p.as_dict()['status'],'review_grip_conflict')
            with self.assertRaises(ValueError):
                Proposal(r,replace(p.window,disputed=()),at,role)
            self.assertEqual(lib.find(Goal(role,'ge',1)).partial,(p,))

    def test_prevent_interruption_loss(self):
        m,v = example()
        v['grip'][5][0]=hand(1,1)
        protected,s = wi.assemble(m,v,'test')
        smooth,_ = wi.assemble(m,v,'test',mode='smooth')
        self.assertEqual(s['locked'],5)
        self.assertTrue(protected.path[5])
        self.assertFalse(smooth.path[5])
        # With three vacant observations on each side this smoother can
        # erase both short rests. It must not join them over a firm regrip.
        self.assertEqual(windows(protected)[0],())
        self.assertEqual(s['inferred'],[2,3,4,6,7,8])
        signed,_ = wi.assemble(m,v,'test',mode='sign')
        self.assertEqual([w.positions for w in windows(signed)[0]],[(1,2,4,5),(5,6,8,9)])
        self.assertNotEqual(protected.revision,smooth.revision)

    def test_unknown_inside(self):
        m,v = example()
        m['frames'][5][2]=1
        for rows in v.values():
            rows[5][1]=None
        r,s = wi.assemble(m,v,'test')
        self.assertEqual(s['missing_grip_views'],[5])
        self.assertEqual(r.rows[5].held,0)
        self.assertEqual(windows(r),((),((30,270,'unknown_inside'),)))
        v['grip'][5][0]=hand(3)
        r,s = wi.assemble(m,v,'test')
        self.assertTrue(r.path[5])
        v['phone'][5].reverse()
        with self.assertRaises(ValueError):
            wi.assemble(m,v,'test')

    def test_mode_and_revision(self):
        m,v = example()
        r,s = wi.assemble(m,v,'test',mode='sign')
        self.assertEqual(len(windows(r)[0]),2)
        r,s = wi.assemble(m,v,'test',mode='agreement')
        self.assertEqual(r.rows[5].held,0)
        r,s = wi.assemble(m,v,'test',mode='median')
        self.assertEqual(s['suppressed'],[5])
        for opts in (dict(mode='other'),dict(batch=0),dict(batch=True)):
            with self.assertRaises(ValueError):
                wi.assemble(m,v,'test',**opts)
        for path in ([], [False]*3, [0]*len(r.path)):
            record = r.record()
            record['reel']['path'] = path
            record['checksum'] = signature(record['reel'])
            with self.assertRaises(ValueError):
                Reel.load(record)
        record = r.record()
        record['reel']['path'][5] = True
        with self.assertRaises(ValueError):
            Reel.load(record)

    def test_gaps(self):
        a,b = [-1.,-1.,-1.],[2.,2.,2.]
        for mode in wi.MODES:
            path = wi.decode(a+b,[False]*3+[True]*3,[0,1,2,9,10,11],1,mode)
            self.assertEqual(path,(False,)*3+(True,)*3)
        for ticks in ([1,1,2],[0,1,0],[1,2,3.]):
            with self.assertRaises(ValueError):
                wi.decode(a,[False]*3,ticks,1,'protected')
        with self.assertRaises(ValueError):
            wi.decode(a,[False,True,False],[0,1,2],1,'protected')

    def test_conflict_display_and_unsupported(self):
        m,v = example()
        r,_ = wi.assemble(m,v,'demo')
        s = Session(Library([r]))
        self.assertIn('没有可选',human(s.respond('这次连续休息了至少20秒吗')))
        self.assertIn('握持冲突',human(s.respond('找我放下哑铃后再拿起前手碰头脸的那次')))
        keep = s.current
        self.assertIn('00:05.000',human(s.respond('这次连续休息了至少20秒吗')))
        self.assertEqual(s.respond('选100')['status'],'invalid_selection')
        self.assertEqual(s.respond('找出揉左耳那一次')['status'],'unsupported_request')
        self.assertIs(s.current,keep)
        with patch.object(s,'ask',side_effect=ValueError('bad index')):
            with self.assertRaisesRegex(ValueError,'bad index'):
                s.respond('选1')


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional torch')
class Layout(unittest.TestCase):
    class Reader:
        def __init__(self):
            import torch
            self.torch = torch
            self.seen = []
            self.checks = []
            self.producer = 'fake'

        def encode(self,images,side):
            self.seen.extend(im.getpixel((0,0))[0] for im in images)
            return len(images),side

        def prepare(self,query,flip,side,n):
            from types import SimpleNamespace
            return SimpleNamespace(input_ids=self.torch.ones(n,5),flip=flip)

        def forward(self,n,side,q):
            v = self.torch.zeros(n,42)
            v[:,33 if q.flip else 32] = 4
            return v

        def full(self,images,q):
            self.checks.append(len(images))
            return self.forward(len(images),112,q)

    def test_padding_and_budget(self):
        m,_ = example()
        m['frames'] = [[0,0,2],[30,30,1],[60,60,0]]
        views = np.full((3,224,336,3),127,np.uint8)
        views[0,:112,224:] = 1
        views[0,112:,224:] = 2
        views[1,112:,224:] = 3
        reader = self.Reader()
        votes,cost = wi.measure(m,views,reader,batch=2)
        self.assertEqual(reader.seen,[1,2,3])
        self.assertEqual(reader.checks,[2]*6+[1]*6)
        self.assertEqual(cost,dict(crops=3,encoded_visual_tokens=48,decoder_rows=18,
                         input_tokens=90,native_check_tokens=90,batch=2))
        reel,s = wi.assemble(m,votes,'test')
        self.assertEqual([r.held for r in reel.rows],[1,1,0])
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)/'a.reel.json'
            with patch.object(wi,'read_views',return_value=(m,views)):
                wi.build('x',out,reader,batch=2)
                self.assertTrue(out.exists() and out.with_suffix('.audit').exists())
                with self.assertRaises(ValueError):
                    wi.build('x',out,reader,batch=2)
        views[1,0,224,0] = 10
        with self.assertRaises(ValueError):
            wi.measure(m,views,reader,batch=2)

    def test_native_mismatch(self):
        m,_ = example()
        views = np.zeros((len(m['frames']),224,336,3),np.uint8)
        reader = self.Reader()
        with patch.object(reader,'full',return_value=reader.torch.zeros(16,42)):
            with self.assertRaises(ValueError):
                wi.measure(m,views,reader)


if __name__ == '__main__':
    unittest.main()
