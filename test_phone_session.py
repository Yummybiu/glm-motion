from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from contact_check import CheckedSession
from episode_video import Archive,write_archive,SIZE
from evidence_thread import EvidenceThread
from hand_audit import anchors, verified, seal, verify_inputs
from hand_evidence import decision, align
from phone_claim import evidence, instructions
from phone_session import PhoneSession, describe
from region_session import AreaIndex
from request_journal import signature, dumps
from test_contact_check import checked
from test_hand_evidence import evidence as full_scores
from test_region_session import sample, FIND, SAME, PREV, DURATION
import wrist_index


PHONE='找出我放下哑铃后、再拿起来之前，手拿着手机的那次。'


def positive():
    t = full_scores()
    return [t[i] for i in [5,6,9,10]]


def build(reel, *, ok=True, data=None, mode='short', missing=False, producer='a'*64):
    names = instructions(mode)
    binding = dict(archive='d'*64,reel=reel.record()['checksum'],views='b'*64,scores='c'*64)
    views, raw = [], []
    for i in anchors(reel):
        a = reel.rows[i]
        views.append(dict(index=i,frame=a.frame-reel.first,pts=a.pts,clock=reel.clock,
                          archive=binding['archive'],source=reel.source,
                          boxes=[] if missing else [[0,0,50,50]],kind='missing' if missing else 'single',
                          rgb=None if missing else signature(i)))
        rows = full_scores() if mode=='full' else positive()
        if not ok:
            rows[0],rows[1] = rows[1],rows[0]
        if not missing:
            raw.append(data if data is not None else rows)
    n = len(raw)
    cost = dict(images=n,rows=n*len(names),vision=n*100,input_tokens=200*n*len(names),
                native_rows=0,native_inputs=0,prompts=signature(names),batch=1)
    return seal(reel,binding,views,raw,cost,producer,mode)


def play(s=None, doc=None, *, values=(3,-1), review=False, **kw):
    s = s or sample()
    base = CheckedSession(AreaIndex([s]),[checked(s,vals=values)])
    q = doc or build(s.reel,**kw)
    return EvidenceThread(PhoneSession(base, {s.reel.clip:q},review_previous=review))


class HandRead(unittest.TestCase):
    def test_orders(self):
        x = full_scores()
        self.assertEqual(evidence(positive())['eligible'],decision(align(x),'phone')['eligible'])
        self.assertEqual(evidence(positive())['phone'],evidence(x)['phone'])
        self.assertEqual(evidence(positive())['grip'],evidence(x)['grip'])
        self.assertEqual([k for k,_ in instructions('short')],['phone0','phone1','grip0','grip1'])
        self.assertRaises(ValueError,instructions,'mix')

    def test_invalid_or_tied(self):
        x = positive()
        x[-1][-1] = 38
        self.assertEqual(evidence(x)['reason'],'invalid_verdict')
        x[0][-1] = 32.5
        self.assertRaises(ValueError,evidence,x)
        self.assertRaises(ValueError,evidence,positive()[:3])
        self.assertRaises(ValueError,evidence,[positive()[0]]*3+[[np.nan,1,1,1,1,32]])
        self.assertFalse(evidence([[0]*5+[32] for _ in range(4)])['eligible'])
        for j in (0,1,2,3):
            y = positive()
            y[j][-1] = 123456
            self.assertFalse(evidence(y)['eligible'])

    def test_missing_and_grip(self):
        w = play(missing=True).ask(PHONE)['answer']
        self.assertEqual(w['check']['reason'],'missing_crop')
        x = positive()
        x[2] = [4,0,-1,-1,-1,32]
        x[3] = [0,2,-1,-1,-1,33]
        w = play(data=x).ask(PHONE)['answer']
        self.assertEqual(w['check']['reason'],'possible_grip')
        self.assertIn('哑铃',describe(w))

    def test_seal_record(self):
        r = sample().reel
        self.assertEqual(anchors(r),(3,))
        q = build(r)
        self.assertEqual(verified(r,q),q)
        other = replace(r,offset=r.offset+1000)
        self.assertRaises(ValueError,verified,other,q)
        for key,value in [('frame',100),('index',4),('pts',0),('source','b'*64),
                          ('rgb','abc'),('boxes',[[1.,2.,3.,4.]]),('kind','apart')]:
            z=deepcopy(q)
            z['body']['views'][0][key]=value
            z['checksum']=signature(z['body'])
            self.assertRaises(ValueError,verified,r,z)
        for key,value in [('rows',0),('native_inputs',-1),('batch',True),('images',3),('vision',32)]:
            z=deepcopy(q)
            z['body']['cost'][key]=value
            z['checksum']=signature(z['body'])
            self.assertRaises(ValueError,verified,r,z)
        for key in ('eligible','reason','rows'):
            z=deepcopy(q)
            z['body']['checks'][0].pop(key)
            z['checksum']=signature(z['body'])
            self.assertRaises(ValueError,verified,r,z)
        self.assertRaises(ValueError,verified,r,{})

    def test_with_archive(self):
        from hashlib import sha256
        from motion_index import _sha
        data = np.full((5,224,336,3),127,np.uint8)
        desc = dict(source=signature('other'),clock=24,width=128,height=128,pose={'pts_step':1})
        inputs = []
        for i in range(len(data)):
            pix = bytes([i])*(SIZE*SIZE*3)
            data[i,:112,224:] = i
            inputs.append((i,3*i,3*i,{0:({'rgb':sha256(pix).hexdigest(),'box':[0,0,112,112]},pix)}))
        with tempfile.TemporaryDirectory() as z:
            p=Path(z)
            write_archive(p/'a.sqlite',desc,inputs)
            ar=Archive(p/'a.sqlite')
            desc['source']=signature('x')
            write_archive(p/'b.sqlite',desc,inputs)
            ar=Archive(p/'b.sqlite')
            meta=dict(schema='motion-input-v1',clip='X',video='x.mp4',source=desc['source'],archive=ar.version,
                      layout=signature('test'),clock=24,step=1,frames=[[i,i*3,1]for i in range(5)],pixels=_sha(data.tobytes()))
            path=p/'samples.npz'
            np.savez(path,views=data,meta=dumps(meta),checksum=signature(meta))
            votes={k:[[[[1,0,32],[0,2,33]],None]for _ in range(5)]for k in wrist_index.ASK}
            r,st=wrist_index.assemble(meta,votes,'producer')
            au=dict(producer='producer',input=signature(meta),votes=votes,stats=st,mode='protected',
                    cost={'batch':16},checksum=r.record()['checksum'],revision=r.revision)
            self.assertEqual(verify_inputs(r,ar,path,au)['archive'],ar.version)
            self.assertRaises(ValueError,verify_inputs,r,Archive(p/'a.sqlite'),path,au)
            self.assertRaises(ValueError,verify_inputs,replace(r,step=3),ar,path,au)
            for x in ('revision','producer','input','checksum'):
                self.assertRaises(ValueError,verify_inputs,r,ar,path,{**au,x:'x'})
            bad=deepcopy(au)
            bad['votes']['head'][3].reverse()
            self.assertRaises(ValueError,verify_inputs,r,ar,path,bad)
            data[1,7,253]=8
            meta['pixels']=_sha(data.tobytes())
            np.savez(path,views=data,meta=dumps(meta),checksum=signature(meta))
            self.assertRaises(ValueError,verify_inputs,r,ar,path,{**au,'input':signature(meta)})


class PhoneTurns(unittest.TestCase):
    def test_first_and_earlier(self):
        s=play()
        start=s.ask(FIND)
        self.assertEqual(start['observation']['relation'],'D')
        earlier=s.ask(PREV)
        check=earlier['answer']['check']
        self.assertEqual(check['view']['index'],3)
        self.assertEqual(check['view']['frame'],9)
        self.assertEqual(check['view']['frame'],earlier['observation']['anchor']['media_frame'])
        self.assertEqual(earlier['observation']['relation'],'phone')
        self.assertTrue(check['eligible'])
        self.assertNotEqual(start['place'],earlier['place'])
        self.assertEqual(earlier['place'],s.ask(DURATION)['place'])
        self.assertEqual(s.ask(PHONE)['place'],earlier['place'])

    def test_reject_keeps_old_focus_and_options_closed(self):
        for question in (PREV,PHONE):
            s=play(ok=False)
            first=s.ask(FIND)
            second=s.ask(question)
            self.assertFalse(second['answer']['check']['eligible'])
            self.assertTrue(second['answer']['withheld'])
            self.assertFalse(second['answer']['matches'])
            self.assertIsNone(second['observation'])
            self.assertEqual(first['place'],second['place'])
            self.assertEqual(s.ask('选1')['answer']['kind'],'clarify')
            self.assertEqual(s.ask(DURATION)['place'],first['place'])
            self.assertEqual(s.ask(SAME)['place'],first['place'])
        self.assertIsNone(play(ok=False).ask(PHONE)['place'])

    def test_previous_with_conflict(self):
        t=sample()
        seq=list(t.reel.rows)
        seq[0]=replace(seq[0],held=0)
        t=replace(t,reel=replace(t.reel,rows=tuple(seq)))
        a=play(t)
        start=a.ask(FIND)
        self.assertEqual(a.ask(PREV)['answer']['status'],'insufficient_support')
        self.assertEqual(start['place'],a.ask(DURATION)['place'])
        b=play(t,review=True)
        b.ask(FIND)
        vote=b.ask(PREV)['answer']
        self.assertTrue(vote['provisional'])
        self.assertIn('repeated_before',vote['issues']['previous'])
        d=b.ask(DURATION)['answer']
        self.assertTrue(d['provisional'])
        self.assertEqual(d['result'],'review')
        c=play(t,review=True,ok=False)
        old=c.ask(FIND)
        no=c.ask(PREV)
        self.assertEqual(no['place'],old['place'])
        self.assertEqual(no['answer']['status'],'review_required')
        self.assertNotIn('provisional',no['answer'])

    def test_multiple_leaders(self):
        t=sample()
        seq=list(t.reel.rows)
        seq[4]=replace(seq[4],phone=seq[3].phone)
        t=replace(t,reel=replace(t.reel,rows=tuple(seq)))
        self.assertEqual(anchors(t.reel),(3,4))
        s=play(t)
        self.assertEqual(s.ask(PHONE)['answer']['status'],'review_required')
        self.assertEqual(s.ask('选2')['answer']['kind'],'clarify')
        self.assertIsNone(s.ask(DURATION)['place'])
        p=s.ask(FIND)
        self.assertEqual(s.ask(PREV)['place'],p['place'])
        self.assertEqual(s.ask('选2')['place'],p['place'])

    def test_non_phone_and_file_mode(self):
        t=sample()
        doc = build(t.reel,mode='full')
        s=play(t,doc)
        self.assertEqual(s.ask(PHONE)['answer']['check']['rows'],15)
        self.assertIsNone(s.ask('找我喝水那次')['observation'])
        self.assertEqual(s.ask(FIND)['answer']['status'],'selected')
        self.assertIsNone(s.ask('这次有没有接电话？')['observation'])
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'K.reel.json').write_text(dumps(t.reel.record()),encoding='utf-8')
            (d/'K.phone.json').write_text(dumps(doc),encoding='utf-8')
            solo=EvidenceThread(PhoneSession.open(d,d))
            self.assertEqual(solo.ask(FIND)['answer']['kind'],'clarify')
            self.assertEqual(solo.ask(PHONE)['answer']['status'],'selected')
            self.assertEqual(solo.ask(SAME)['answer']['kind'],'clarify')
            self.assertEqual(solo.ask('选1')['answer']['status'],'invalid_selection')

    def test_damaged_and_mixed_records(self):
        a,b=sample(),sample('W')
        r=CheckedSession(AreaIndex([a,b]),[checked(a),checked(b)])
        self.assertRaises(ValueError,PhoneSession,r,{})
        docs={'K':build(a.reel),'W':build(b.reel,mode='full')}
        self.assertRaises(ValueError,PhoneSession,r,docs)
        docs['W']=build(b.reel)
        q=PhoneSession(r,docs)
        self.assertRaises(ValueError,PhoneSession,q,docs)
        docs['K']['body']['checks'][0]['eligible']=False
        self.assertEqual(q.ask(PHONE)['status'],'review_required')
        self.assertRaises(ValueError,PhoneSession,r,docs)
        self.assertRaises(ValueError,PhoneSession,r,docs,review_previous='yes')
        self.assertRaises(ValueError,PhoneSession,r,docs,coarse=1)

    def test_return_to_earlier_with_no_match_keeps_current_place(self):
        x = sample()
        r = replace(x.reel,rows=tuple(replace(s,phone=0) for s in x.reel.rows))
        s = play(replace(x,reel=r))
        p = s.ask(FIND)['place']
        self.assertEqual(s.ask(PREV)['answer']['status'],'no_supported_candidate')
        self.assertEqual(s.ask(DURATION)['place'],p)
        # A fresh search has no implicit link to the previous focus.
        self.assertIsNone(s.ask(PHONE)['place'])
        self.assertEqual(s.ask(DURATION)['answer']['status'],'select_one_first')

    def test_review_flag_survives_rejection_and_disjoint_same_interval_question(self):
        x = sample()
        r = replace(x.reel,rows=(replace(x.reel.rows[0],held=0),*x.reel.rows[1:]))
        a = replace(x,reel=r)
        for missing in ((),((4,'B'),)):
            base = CheckedSession(AreaIndex([a]),[checked(a,omit=missing)])
            s = EvidenceThread(PhoneSession(base,{'K':build(r)},review_previous=True))
            s.ask(FIND)
            p = s.ask(PREV)
            self.assertTrue(p['answer']['provisional'])
            ct = s.ask(SAME)
            self.assertEqual(ct['place'],p['place'])
            self.assertEqual(bool(ct['observation']),not missing)
            if ct['observation']:
                self.assertTrue(ct['answer']['provisional'])
                self.assertEqual(ct['answer']['issues'],p['answer']['issues'])
            self.assertEqual(s.ask(PREV)['place'],p['place'])
            self.assertTrue(s.ask(DURATION)['answer']['provisional'])

    def test_different_sources_and_focused_scope(self):
        a,b = sample(),sample('W')
        base = AreaIndex([a,b])
        docs = {'K':build(a.reel),'W':build(b.reel,ok=False)}
        for k in ('K','W'):
            r = CheckedSession(base,[checked(a),checked(b)],clip=k)
            s = EvidenceThread(PhoneSession(r,docs))
            first = s.ask(FIND)
            p = s.ask(PREV)
            self.assertEqual(p['answer']['scope'],k)
            self.assertEqual(p['answer']['check']['view']['source'],base.base.reels[k].source)
            self.assertEqual(bool(p['observation']),k=='K')
            self.assertEqual(first['place']==p['place'],k=='W')
        docs['K'] = docs['W']
        self.assertRaises(ValueError,PhoneSession,r,docs)


if __name__=='__main__':
    unittest.main()
