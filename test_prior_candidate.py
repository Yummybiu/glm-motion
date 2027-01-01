from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase,skipUnless
import unittest

import numpy as np

import witness_gap as gap
import prior_candidate as earlier
import earlier_instant as instant
import review_seek as seek
import evidence_origin as eo
from claim_reader import key,receipt
from request_journal import signature,dumps
from relation_choice import ask,_check_questions
import test_review_session as fixture
import test_earlier_instant as still
from test_look_session import sample,example,Look,Saved,Timeline,Schedule,checked


POS=[[2.,0.,32],[0.,2.,33]]
NEG=[[0.,2.,33],[2.,0.,32]]
YES=POS+NEG+POS
FREE=NEG+POS+POS
POINTS=tuple((14.,46.) if i==9 else (40.,46.) if i==10 else
             (31.,50.) if i in (11,12) else (31.,26.) for i in range(17))


def record(rows=FREE):
    return gap.receipt('judge','b'*64,rows)


def with_signs(r,signs,path=None):
    rows=tuple(replace(x,held={'+':1,'-':-1,'?':0}[v]) for x,v in zip(r.rows,signs,strict=True))
    return replace(r,rows=rows,path=() if path is None else tuple(x=='+' for x in path))


class Protocol(TestCase):
    def test_polarity_and_abstention(self):
        for rows,vote in ((YES,1),(FREE,-1),(POS*3,0),(NEG*2+POS,0),
                          (POS+NEG*2,0),(NEG+POS+[[1,1,32],[1,1,32]],0)):
            r=record(rows)
            self.assertEqual(gap.require('judge','b'*64,r,['0','1']),vote)
            self.assertEqual(gap.require('judge','b'*64,r,['1']),max(0,vote))
        for i in range(6):
            altered=deepcopy(YES)
            altered[i][-1]=45
            self.assertEqual(record(altered)['vote'],0)
        self.assertEqual(len(gap.QUESTIONS),6)
        self.assertEqual(_check_questions(gap.QUESTIONS),gap.QUESTIONS)

    def test_malformed_model_answer(self):
        for row in ([2,1,33],[True,1,32],[1,float('nan'),33],[1,0,32.5],
                    [1,2,-1],[1,2,3,33],[1,2,32],None,[1,1,float('inf')]):
            self.assertRaises(ValueError,record,[row]+FREE[1:])
        self.assertRaises(ValueError,record,FREE[:-1])
        self.assertRaises(ValueError,gap.receipt,'','b'*64,YES)
        self.assertRaises(ValueError,gap.receipt,'x','123',YES)
        self.assertRaises(ValueError,gap.require,'bad','b'*64,record(),['0'])
        self.assertRaises(ValueError,gap.require,'judge','a'*64,record(),['1'])
        self.assertRaises(ValueError,gap.require,'judge','b'*64,record(),[])
        b=record()
        b['vote']=1
        self.assertRaises(ValueError,gap.require,'judge','b'*64,b,['0'])
        for q in ([],(),('a',),(('b',''),),(('a','1'),('a','2'))):
            self.assertRaises(ValueError,_check_questions,q)
        self.assertRaises(ValueError,ask,None,None,np.zeros((224,224,3)),gap.QUESTIONS)

    def test_historical_only(self):
        u=gap.Forecast('1'*64,'motion',3,9,7,POINTS)
        for edit in (dict(binding='1'),dict(past=9),dict(index=True),dict(frame=-1),
                     dict(points=POINTS[:-1]),dict(points=((1.,float('nan')),)+POINTS[1:]),
                     dict(revision=' '),dict(points=[*POINTS])):
            self.assertRaises(ValueError,replace,u,**edit)
        for k in ('binding','revision','frame','index'):
            other=replace(u,**{k:dict(binding='2'*64,revision='r',index=2,frame=10)[k]})
            self.assertRaises(ValueError,other.require,u.binding,'motion',3,9)
        self.assertRaises(ValueError,gap.crop,None,None)

    def test_range_excludes_candidate_start_but_allows_endpoint(self):
        r=sample().reel
        self.assertRaises(ValueError,earlier.bracket,r,3,3)
        self.assertRaises(ValueError,earlier.bracket,r,-1,6)
        self.assertRaises(ValueError,earlier.bracket,r,1,12)
        self.assertRaises(ValueError,earlier.bracket,replace(r,clock=25),3,5)
        for tick,end,state in ((3,4,'open_end'),(3,5,'candidate'),(1,5,'conflicting_action')):
            self.assertEqual(earlier.bracket(r,tick,end)[1],state)
        w=earlier.bracket(r,3,5)[0]
        self.assertEqual(w['if_one_unbroken_event'],dict(min_seconds=2.,max_seconds=4.))
        x=with_signs(r,'++-?-++---++','++---++---++')
        z=earlier.bracket(x,3,6)[0]
        self.assertEqual([u['index']for u in z['unread']],[3])
        x=with_signs(r,'++-+-++---++','++---++---++')
        self.assertEqual(earlier.bracket(x,3,6)[1],'conflicting_action')
        self.assertEqual([u['index'] for u in earlier.bracket(x,2,6)[0]['possible_grip']],[3])
        x=with_signs(r,'+?---++---++','++---++---++')
        self.assertEqual(earlier.bracket(x,3,6)[1],'unobserved_edge')
        x=with_signs(r,'++?--++---++','++---++---++')
        self.assertEqual(earlier.bracket(x,2,6)[1],'outside_free_samples')


@skipUnless(find_spec('av') and find_spec('cv2'),'video replay requires PyAV and OpenCV')
class FileTest(TestCase):
    def setUp(self):
        f=fixture.Replay()
        self.f=f
        self.addCleanup(f.doCleanups)
        f.setUp()
        r=f.e.reel
        # The previous interval has a real unknown between two free observations.
        # Its phone point may be checked on the same display ordinal as an unknown grip.
        r=with_signs(r,'++-?-++---++','++---++---++')
        z=sample()
        idx=np.array([3,4,5])
        base=example().timeline.schedule
        # Rebuild the remaining area's allowed sites on the original clock.
        reg=Schedule(base.expected[idx],base.seed[idx],np.eye(3),np.eye(3),
                     np.array([7,8,9]),(6,6,6),tuple(range(3)))
        f.e=Look(Timeline(r,reg,'1'*64),Saved(checked(replace(z,reel=r))))
        f.begin()
        self.binding=eo.Binding(r.record()['checksum'],r.source,f.ar.version,seek._grid(f.ar),
                                '1'*64,'2'*64,'offline',24)
        c=seek.build(f.video,f.ar)
        self.v=self.binding.open(r,f.ar,f.video,c,signature(c))
        self.bank={}
        self.gaps={}

    def pose(self,i):
        return gap.Forecast(self.binding.fingerprint,'motion',i,3*i,3*i-1,POINTS)

    def inspect(self,*,action=still.YES,extra=FREE,pose=None,budget=2,question=earlier.QUESTION):
        def read(rgb,q,kind):
            tag=(key(rgb),q,kind)
            self.bank[tag]=receipt('phone',*tag,action)
            return self.bank[tag]
        def cue(rgb):
            item=gap.receipt('judged',key(rgb),extra)
            self.gaps[key(rgb)]=item
            return item
        return earlier.inspect(self.f.t,self.v,self.binding,question,read,'phone',pose or self.pose,
                               'motion',cue,'judged',budget=budget)

    def verify(self,log):
        return earlier.verify(self.f.t,self.v,self.binding,earlier.QUESTION,
            lambda *k:self.bank[k],'phone',self.pose,'motion',self.gaps.__getitem__,'judged',log)

    def test_proof(self):
        first=dumps(self.f.t.transcript())
        log,pics=self.inspect()
        b=log['body']
        self.assertEqual(b['instant']['body']['hit']['index'],3)
        self.assertEqual([r['index'] for r in b['review']],[3])
        self.assertEqual((b['status'],b['images'],b['rows']),('sampled_candidate',2,8))
        self.assertFalse(any(b[q] for q in ('nearest_confirmed','continuity_confirmed','interval_confirmed')))
        self.assertIn('未确认',earlier.describe(log)[-1])
        checked=self.verify(log)
        self.assertTrue(np.array_equal(checked['gap'][3],pics['gap'][3]))
        self.assertEqual(first,dumps(self.f.t.transcript()))
        self.assertEqual(self.f.t.reader.current.at,8)
        bad=deepcopy(log)
        bad['body']['interval_confirmed']=True
        bad['checksum']=signature(bad['body'])
        self.assertRaises(ValueError,self.verify,bad)
        self.assertRaises(ValueError,earlier.describe,bad)
        self.gaps.clear()
        self.assertRaises(ValueError,self.verify,log)

    def test_negative_or_partial_input(self):
        for kwargs,status,n in ((dict(budget=0),'needs_review',1),
                                (dict(pose=lambda i:None),'needs_review',1),
                                (dict(extra=YES),'possible_interruption',2),
                                (dict(extra=POS*3),'needs_review',2),
                                (dict(action=still.NO),'no_instant',1)):
            log,_=self.inspect(**kwargs)
            b=log['body']
            self.assertEqual((b['status'],b['images']),(status,n))
            self.assertFalse(b['interval_confirmed'])
            if status=='possible_interruption':
                self.assertIsNone(b['event']['if_one_unbroken_event'])
                self.assertEqual(b['interruption'],3)
            if status=='no_instant':self.assertIsNone(b['event'])
            self.assertTrue(earlier.describe(log))

    def test_missing_projection(self):
        def off(i):
            return replace(self.pose(i),points=((-1.,-1.),)*17)
        b=self.inspect(pose=off)[0]['body']
        self.assertEqual((b['addresses'],b['images'],b['rows'],b['still_unknown']),(2,1,2,[3]))

    def test_reject(self):
        for q in (instant.QUESTION,'那找前一次拿手机的间歇。',None):
            self.assertRaises(ValueError,self.inspect,question=q)
        for n in (False,3,-1,1.5):
            self.assertRaises(ValueError,self.inspect,budget=n)
        self.assertRaises(ValueError,self.inspect,pose=lambda i:replace(self.pose(i),index=i+1))
        self.assertRaises(ValueError,self.inspect,pose=lambda i:'wrong')
        def change(i):
            self.f.t.ask('别的动作')
            return self.pose(i)
        self.assertRaises(ValueError,self.inspect,pose=change)


if __name__=='__main__':unittest.main()
