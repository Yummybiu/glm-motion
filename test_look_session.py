from dataclasses import replace
from pathlib import Path
from unittest import TestCase
import tempfile

import numpy as np

from test_region_session import sample, FIND, SAME, PREV, DURATION
from test_contact_check import checked
from test_phone_session import build
from evidence_thread import EvidenceThread, identity
from look_session import Look, Saved, LookSession, Timeline
from joint_look import Schedule


def example(s=None,**kw):
    s = s or sample()
    f = np.zeros((6,2,4))
    f[0,:,0], f[2,:,1], f[3,:,1], f[4,:,3] = 1,1,.95,1
    priors = Schedule(f, np.array([0,0,0,.8,1,0]),np.eye(6),np.eye(6),
                      [2,3,4,7,8,9],(1,1,1,6,6,6),tuple(range(6)))
    timeline = Timeline(s.reel,priors,'1'*64)
    return Look(timeline,Saved(checked(s)),**kw)


class ActiveTests(TestCase):
    def test_followups(self):
        look=example()
        reader=LookSession(look,phone=build(look.reel))
        t=EvidenceThread(reader)
        first=t.ask(FIND)
        self.assertEqual(t.reader.current.at,8)
        self.assertEqual(first['answer']['status'],'selected')
        self.assertEqual(first['answer']['look']['cost']['attempts'],4)
        self.assertEqual(first['answer']['look']['cost']['language_rows'],22)
        one=t.reader.current
        again=t.ask(SAME)
        self.assertEqual(t.reader.current.at,7)
        self.assertEqual(first['place'],again['place'])
        self.assertEqual(again['observation']['relation'],'B')
        self.assertEqual(sorted(v['index'] for v in again['answer']['look']['visits']),[7,8,9])
        self.assertEqual(t.reader.index.area(one),'D')
        self.assertEqual(t.ask(DURATION)['answer']['result'],'exclude')
        self.assertEqual(t.ask('这次有没有摸过额头、头顶、头发或后脑？')['place'],again['place'])
        result=t.ask(PREV)
        self.assertEqual(result['answer']['status'],'selected')
        self.assertEqual(t.reader.current.at,3)
        self.assertNotEqual(first['place'],result['place'])
        self.assertEqual(t.ask(DURATION)['answer']['event']['target'],'phone')
        self.assertEqual(first['place'],identity(one))
        self.assertEqual(reader.index.event(one)['area'],'D')

    def test_two_requests_one_budget(self):
        look=example()
        second=FIND.replace('耳朵或太阳穴','嘴、下巴或下颌')
        a=look.search(FIND,second)
        self.assertEqual(len(a['visits']),4)
        self.assertEqual(a['cost']['language_rows'],24)
        self.assertEqual(a['answers']['D']['index'],8)
        self.assertEqual(a['answers']['B']['index'],4)
        for q in (PREV,SAME,FIND,'查找左手'):
            with self.assertRaises(ValueError):
                look.search(FIND,q)

    def test_abstain_inside(self):
        s=sample()
        look=example(s)
        cnt=[]
        getter=look.source.rank
        def ask(i):
            cnt.append(i)
            return getter(i)
        look.source.rank=ask
        t=EvidenceThread(LookSession(look))
        self.assertEqual(t.ask(SAME)['answer']['status'],'select_one_first')
        self.assertEqual(cnt,[])
        x=t.ask(FIND)
        cnt.clear()
        q=t.ask('这次手碰过眉眼、鼻子或面颊吗？')
        self.assertEqual(q['answer']['status'],'no_supported_candidate')
        self.assertCountEqual(cnt,[7,8,9])
        self.assertEqual(x['place'],q['place'])
        self.assertIsNone(q['observation'])
        self.assertEqual(t.ask('选1')['answer']['status'],'invalid_selection')
        self.assertEqual(t.ask('相邻另一位做了什么动作')['place'],x['place'])

    def test_reject_unbound_and_preserve_prior(self):
        s=sample()
        look=example(s)
        with self.assertRaises(ValueError):
            Look(look.timeline,Saved(checked(sample('Other'))))
        with self.assertRaises(ValueError):
            look.find('D',interval=(1,2,5,6))
        with self.assertRaises(ValueError):
            Look(look.timeline,look.source,budget=5)
        t=EvidenceThread(LookSession(look,phone=build(look.reel,ok=False)))
        first=t.ask(FIND)
        out=t.ask(PREV)
        self.assertEqual(out['answer']['status'],'review_required')
        self.assertEqual(first['place'],out['place'])
        self.assertEqual(t.ask(DURATION)['answer']['event']['area'],'D')

    def test_inside_rejection_and_tie(self):
        for s in (sample(absent=True),sample(tie=True)):
            look=example(s)
            a=look.find('D',interval=(6,7,9,10))
            self.assertIsNone(a['answers']['D']['index'])
            if s.scores[8] is None:
                self.assertEqual(a['cost']['images'],3)
        x=example()
        missing=replace(x.source._data.scores,crops=tuple(None for i in x.reel.rows),
                         scores=tuple(None for i in x.reel.rows))
        a=Look(x.timeline,Saved(checked(missing))).find('D')
        self.assertEqual(a['cost']['images'],0)
        self.assertEqual(a['cost']['attempts'],4)
        self.assertIsNone(a['answers']['D']['index'])

    def test_forecast_swap(self):
        s=sample()
        n=len(s.reel.rows)
        a=np.zeros((n,17,2))
        t=Timeline.from_poses(s.reel,a,a,[a,a],'a'*64,missing=(3,))
        self.assertEqual(tuple(t.schedule.seconds),(2,3,4,7,8,9))
        self.assertEqual(t.schedule.seed[1],0)
        with tempfile.TemporaryDirectory() as f:
            p=Path(f)/'timing.json'
            t.write(p)
            self.assertEqual(Timeline.open(s.reel,p).record(),t.record())
            with self.assertRaises(FileExistsError):
                t.write(p)
            with self.assertRaises(ValueError):
                Timeline.open(sample('Other').reel,p)
        a=t.record()
        a['body']['forecast']['seed'][1]=1.
        with self.assertRaises(ValueError):
            Timeline.load(s.reel,a)
        with self.assertRaises(ValueError):
            replace(t,schedule=replace(t.schedule,seconds=np.array([2,3,4,7,8,9.5])))
        with self.assertRaises(ValueError):
            replace(t,schedule=None)
        with self.assertRaises(ValueError):
            Timeline.load(s.reel,{'body':{}})

    def test_empty(self):
        s=sample()
        a=replace(s.reel,rows=tuple(replace(v,held=1) for v in s.reel.rows))
        x=replace(s,reel=a)
        t=Timeline(a,None,'d'*64)
        look=Look(t,Saved(checked(x)))
        self.assertEqual(look.search(FIND)['answers']['D']['reason'],'no_interval')
        self.assertEqual(look.search(FIND)['cost']['language_rows'],0)
        self.assertIsNone(EvidenceThread(LookSession(look)).ask(FIND)['place'])

    def test_no_access_to_unpaid_poses(self):
        a=example()
        foot=a.source.rank
        checks=a.source.check
        visited=[]
        def record(i):
            visited.append(i)
            return foot(i)
        def confirm(i,c):
            self.assertIn(i,visited)
            return checks(i,c)
        a.source.rank=record
        a.source.check=confirm
        r=a.find('D')
        self.assertEqual(visited,[row['index'] for row in r['visits']])
        self.assertEqual(len(visited),len(set(visited)))
        self.assertEqual(len(r['checks']),1)

    def test_previous_area_restricts_range(self):
        t=EvidenceThread(LookSession(example()))
        t.ask(FIND)
        x=t.ask('那找前一次手碰过嘴、下巴或下颌的间歇。')
        self.assertEqual(x['answer']['status'],'selected')
        self.assertEqual(x['answer']['coverage'],'immediately_preceding_eligible_rest_only')
        self.assertEqual(t.reader.current.at,4)
        self.assertEqual(x['answer']['look']['cost']['attempts'],3)
