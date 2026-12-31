from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from motion_events import Sample, Reel
from request_journal import signature, dumps
from region_session import Scores, AreaIndex, AreaSession, fine_request, render, AREAS
from region_index import requests, aligned, read_views, assemble, crop


FIND = '找出我放下哑铃后、再拿起来之前，手碰到耳朵或太阳穴的那次。'
SAME = '这次手碰过嘴、下巴或下颌吗？'
PREV = '那找前一次拿手机的间歇。'
DURATION = '这次真的连续休息了至少20秒吗？中途拿起来过也算中断。'


def sample(clip='K', *, tie=False, absent=False):
    states = 'HHFFFHHFFFHH'
    shots = tuple(Sample(i*3+100, 8+12*i, 1 if s=='H' else -1, 5 if i==3 else 0,
                         9 if i==3 else 0) for i,s in enumerate(states))
    reel = Reel(clip, clip+'.mp4', signature(clip), 'a'*64, 24, 2, 8, 24*30, 100, shots)
    readings = []
    for i,_ in enumerate(states):
        # A stronger mouth candidate in a different interval and an isolated
        # ear detection on a definitely held frame must not leak into answers.
        readings.append((2 if i==2 else 0,
                         9 if i==4 else 3 if i==7 else 0, 0,
                         8 if i==6 else 7 if i==8 or tie and i==9 else 0))
    if absent:
        readings[8] = None
    return Scores(reel, 'b'*64, tuple(signature([clip,i]) for i in range(len(states))), tuple(readings))


class AreaTests(unittest.TestCase):
    def setUp(self):
        self.v = sample()
        self.s = AreaSession(AreaIndex([self.v]))

    def test_roundtrip(self):
        self.assertEqual(self.v, Scores.load(self.v.reel, self.v.record()))
        stale = sample('Q')
        with self.assertRaises(ValueError):
            Scores.load(stale.reel, self.v.record())
        different = replace(self.v.reel, offset=0)
        with self.assertRaises(ValueError):
            Scores.load(different, self.v.record())
        with self.assertRaises(ValueError):
            AreaIndex([self.v, replace(stale, revision='f'*64)])

    def test_nonfinite_or_unbound(self):
        with self.assertRaises(ValueError):
            replace(self.v, scores=((1,2,3,float('nan')),)+self.v.scores[1:])
        with self.assertRaises(ValueError):
            replace(self.v, crops=(None,)+self.v.crops[1:])
        with self.assertRaises(ValueError):
            replace(self.v, scores=self.v.scores[:-1])

    def test_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            (src/'K.reel.json').write_text(dumps(self.v.reel.record()),encoding='utf-8')
            (src/'K.areas.json').write_text(dumps(self.v.record()),encoding='utf-8')
            self.assertEqual(AreaIndex.open(d,d).key, self.s.index.key)
            self.assertEqual(AreaSession(AreaIndex.open(d,d)).ask(FIND)['status'],'selected')

    def test_same_interval_is_not_a_new_search(self):
        answer = self.s.ask(FIND)
        self.assertIn('耳朵或太阳穴', render(answer))
        self.assertEqual(answer['matches'][0]['crop'],self.v.crops[8])
        self.assertEqual(self.s.current.at,8)
        prior = self.s.current
        inside = self.s.ask(SAME)
        self.assertEqual(inside['based_on'],prior.window.key)
        self.assertEqual(self.s.current.at,7)
        self.assertEqual(prior.window.positions,self.s.current.window.positions)
        self.assertEqual(inside['matches'][0]['area'],'B')
        self.assertEqual(self.s.ask(DURATION)['result'],'exclude')
        self.s.ask('找我放下哑铃后再拿起前手碰嘴、下巴或下颌的那段')
        self.assertEqual(self.s.current.at,4)

    def test_previous_phone_and_duration(self):
        self.s.ask(FIND)
        before = self.s.current
        reply = self.s.ask(PREV)
        self.assertEqual((self.s.current.at,self.s.current.target),(3,'phone'))
        self.assertLessEqual(self.s.current.points[-1], before.points[0])
        self.assertEqual(reply['earlier_than'],before.window.key)
        self.assertNotIn('area',reply['matches'][0])
        self.assertNotIn('area',self.s.ask(DURATION)['event'])
        focus = self.s.current
        self.assertEqual(self.s.ask(PREV)['status'],'no_supported_candidate')
        self.assertEqual(self.s.current,focus)

    def test_no_anchor_grafting(self):
        self.s.ask(FIND)
        before = self.s.current
        self.assertEqual(self.s.ask('这次手碰过额头、头顶、头发或后脑吗？')['matches'],[])
        self.assertEqual(self.s.current,before)
        self.s.ask('那找前一次手碰过额头、头顶、头发或后脑的间歇')
        self.assertEqual(self.s.current.at,2)

    def test_ambiguity_no_fallback(self):
        self.s.ask(FIND)
        focus = self.s.current
        for txt in [FIND.replace('耳朵或太阳穴','耳朵'),FIND.replace('碰','没碰'),
                    FIND.replace('手碰','左手碰'), '这次只碰了耳朵吗？','这次碰了脸吗？',
                    '<bad>', '换另一个人', '']:
            with self.subTest(txt=txt):
                q = self.s.respond(txt)
                self.assertEqual(q['kind'],'clarify')
                self.assertEqual(focus,self.s.current)
        self.assertEqual(AreaSession(AreaIndex([sample(absent=True)])).ask(FIND)['matches'],[])

    def test_ties_and_selection(self):
        s = AreaSession(AreaIndex([sample(tie=True)]))
        q = s.ask(FIND)
        self.assertEqual(q['status'],'select_one_first')
        self.assertIsNone(s.current)
        self.assertEqual(s.respond(SAME)['kind'],'clarify')
        self.assertEqual(s.ask('选2')['event']['area'],'D')
        self.assertEqual(s.current.at,9)

    def test_no_time_travel_across_sources(self):
        s = AreaSession(AreaIndex([sample(),sample('Q')]))
        s.ask(FIND)
        self.assertEqual(s.ask('选2')['event']['clip'],'Q')
        self.assertEqual(s.ask(PREV)['matches'][0]['clip'],'Q')

    def test_conflict_keeps_initial_focus(self):
        s = self.s
        changed = list(self.v.reel.rows)
        changed[0] = replace(changed[0],held=-1)
        v = replace(self.v,reel=replace(self.v.reel,rows=tuple(changed)))
        s = AreaSession(AreaIndex([v]))
        s.ask(FIND)
        x=s.current
        q=s.ask(PREV)
        self.assertEqual(q['status'],'insufficient_support')
        self.assertEqual(q['matches'],[])
        self.assertEqual(x,s.current)
        self.assertIn('暂缓',render(q))

    def test_strict_winner(self):
        v = self.v
        r = list(v.scores)
        r[8] = (2,1,7,7)
        self.assertEqual(AreaSession(AreaIndex([replace(v,scores=tuple(r))])).ask(FIND)['matches'],[])

    def test_options(self):
        votes=[]
        for order, text in requests():
            self.assertEqual(set(order),set('ABCDN'))
            vals=[{'A':7,'B':2,'C':1,'D':4,'N':3}[j]for j in order]
            votes.append(vals+[32+order.index('A')])
        self.assertEqual(aligned(votes),(4.,-1.,-2.,1.))
        votes[2][-1] = 50
        self.assertIsNone(aligned(votes))
        with self.assertRaises(ValueError):
            aligned(votes[:4])
        votes[2][-1] = 32
        with self.assertRaises(ValueError):
            aligned(votes)

    def test_evidence_reader(self):
        v = self.v.reel
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/'a.npz'
            header=dict(source=v.source,archive='d'*64,layout='e'*64,clock=v.clock,step=v.step,
                        timeline=[[r.frame-v.first,r.pts,None,None] for r in v.rows])
            rgb=np.zeros((0,280,280,3),np.uint8)
            np.savez(f,rgb=rgb,header=dumps(header),checksum=signature(header))
            meta,obs=read_views(f,v)
            self.assertEqual(len(obs),0)
            side=assemble(v,meta,[], 'model')
            self.assertTrue(all(x is None for x in side.scores))
            with self.assertRaises(ValueError):
                assemble(v,meta,[[]], 'model')
            header['timeline'][0][1]+=1
            np.savez(f,rgb=rgb,header=dumps(header),checksum=signature(header))
            with self.assertRaises(ValueError):
                read_views(f,v)

    @unittest.skipUnless(find_spec('cv2'), 'install OpenCV for image tests')
    def test_crop_and_visibility(self):
        image=np.zeros((720,1280,3),np.uint8)
        image[:,:,0]=17
        pose=np.full((17,3),1.)
        self.assertIsNone(crop(image,None))
        box,patch=crop(image,pose)
        self.assertEqual(box,(0,0,280))
        self.assertEqual(patch[2,2].tolist(),[0,0,17])
        pose[:3,2]=0
        self.assertIsNone(crop(image,pose))
        pose[0,2]=np.nan
        with self.assertRaises(ValueError):
            crop(image,pose)
