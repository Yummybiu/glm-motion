from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np
from episode_video import Archive, write_archive, digest, SIZE
from library_session import Collection, CollectionSession
from motion_events import Sample
from test_look_session import example, sample, FIND, DURATION
from evidence_thread import EvidenceThread
from request_journal import signature, dumps
import review_session as session


def col(a,b):
    return [float(a),float(b),-8.,-8.,-8.,32+int(b>a)]


def vote(a,b):
    return dict(prompts=signature(session.ASK),producer='offline-test',rows=[col(a,0),col(0,b)])


POS=vote(5,2)
NEG=vote(-1,-2)
UNSURE=vote(1,-2)


class Match(unittest.TestCase):
    def test_vote(self):
        for state,v in ((1,POS),(-1,NEG),(0,UNSURE),(0,vote(0,0))):
            self.assertEqual(session.predicate(v['rows']),state)
        self.assertEqual(session.predicate([col(3,0),[0,0,9.,0.,0.,34]]),0)
        for v in (None,[col(1,2)],[col(1,2),col(1,2)[:-1]],
                  [col(1,2),[1.,2.,3.,4.,5.,32]],[col(1,2),col(1,1.e10)]):
            self.assertRaises(ValueError,session.predicate,v)

    def test_missing_and_partial(self):
        at=dict(index=2,media_frame=15,pts=4,clock=5)
        image=dict(index=2,frame=15,pts=4,clock=5,rgb='f'*64,kind='single')
        self.assertEqual(session.receipt(at,image,NEG)[1].state,0)
        self.assertEqual(session.receipt(at,image,POS)[1].state,1)
        self.assertEqual(session.receipt(at,dict(image,kind='apart'),NEG)[1].state,-1)
        blank=dict(image,kind='missing',rgb=None)
        self.assertEqual(session.receipt(at,blank,None)[1].state,0)
        for p,val in ((image,None),(blank,NEG),(dict(image,pts=3),NEG),(image,dict(NEG,prompts='wrong')),
                      (image,dict(NEG,producer=''))):
            self.assertRaises(ValueError,session.receipt,at,p,val)

    def test_no_current_search(self):
        with self.assertRaises(ValueError):
            session.run(EvidenceThread(CollectionSession(Collection([example()]))),'none','none',None)


@unittest.skipUnless(find_spec('av') and find_spec('cv2'),'video packages missing')
class Replay(unittest.TestCase):
    def setUp(self):
        import av
        import cv2
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.root=Path(f.name)
        s=sample()
        src=self.root/'K.mp4'
        with av.open(str(src),'w')as dst:
            v=dst.add_stream('libx264',rate=3)
            v.width=v.height=72
            for i in range(len(s.reel.rows)*3):
                img=np.full((72,72,3),[i*4,7*i,222-i],dtype=np.uint8)
                for packet in v.encode(av.VideoFrame.from_ndarray(img,format='bgr24')):
                    dst.mux(packet)
            for packet in v.encode():dst.mux(packet)
        with av.open(str(src))as c:
            tb=c.streams.video[0].time_base
            frames=[(p.pts,p.to_ndarray(format='bgr24'))for p in c.decode(video=0)]
        observations=[]
        entries=[]
        for j,o in enumerate(s.reel.rows):
            f=3*j
            pts,img=frames[f]
            observations.append(Sample(f+24,pts,o.held,o.head,o.phone))
            buf=cv2.resize(img[:,:,::-1],(SIZE,SIZE),interpolation=cv2.INTER_LINEAR).tobytes()
            patch=dict(box=[0,0,72,72],rgb=sha256(buf).hexdigest())
            entries.append((f,pts,(pts-frames[0][0])*tb.numerator,{0:(patch,buf),1:(patch,buf)}))
        info=dict(source=digest(src),clock=tb.denominator,width=72,height=72,pose=dict(pts_step=tb.numerator))
        archive=self.root/'K.sqlite'
        write_archive(archive,info,entries)
        self.ar=Archive(archive)
        self.video=src
        reel=replace(s.reel,clock=tb.denominator,step=tb.numerator,origin=frames[0][0],
             rows=tuple(observations),source=info['source'],first=24,offset=8*tb.denominator)
        self.e=example(replace(s,reel=reel))
        self.begin()

    def begin(self,limit=3):
        self.t=EvidenceThread(CollectionSession(Collection([self.e])))
        self.t.ask(FIND)
        self.t.ask(DURATION.replace('20',str(limit)))
        self.p=self.t.reader.current
        self.assertEqual(self.p.at,8)
        return self.t

    def go(self,answer,**kw):
        return session.run(self.t,self.root,self.root,lambda rgb:answer,**kw)

    def test_action_and_replay(self):
        before=dumps(self.t.transcript())
        log,pics=self.go(POS)
        p=log['body']['result']['review']
        self.assertEqual((p['paid'],p['interruption']),(1,'review_grip'))
        self.assertEqual(list(pics),[8])
        self.assertEqual(p['end']['upper']['around_action'],0)
        self.assertEqual(p['end']['upper']['anywhere'],2*self.ar.clock)
        self.assertEqual(p['action']['frame'],48)
        self.assertEqual(p['action']['media_frame'],24)
        self.assertFalse(p['continuity_verified'])
        self.assertIn('暂缓',''.join(session.describe(log)))
        self.assertEqual(before,dumps(self.t.transcript()))
        session.validate(self.t,self.ar,self.video,log,lookup=lambda key:POS)
        with self.assertRaises(ValueError):
            session.validate(self.t,self.ar,self.video,log,lookup=lambda key:NEG)
        path=self.root/'demo'
        session.save_local(path,self.t,log,pics)
        self.assertTrue((path/'wrist_8.png').is_file())
        self.assertTrue((path/'review.json').is_file())
        self.assertRaises(FileExistsError,session.save_local,path,self.t,log,pics)

    def test_unknown_does_not_confirm(self):
        for v in (NEG,UNSURE):
            log,pics=self.go(v)
            p=log['body']['result']['review']
            self.assertEqual(len(pics),1)
            self.assertEqual(p['start'],p['end'])
            self.assertFalse(p['continuity_verified'])
            self.assertIn('不能确认',''.join(session.describe(log)))

    def test_short_no_observation(self):
        self.begin(20)
        log,pics=session.run(self.t,self.root,self.root,lambda img:self.fail())
        self.assertEqual(pics,{})
        self.assertTrue(log['body']['config']['already_excluded'])
        self.assertEqual(log['body']['config']['budget'],0)
        _,pics=self.go(POS,even_if_short=True)
        self.assertEqual(len(pics),1)

    def test_support(self):
        r=self.p.clip
        values=[-1.]*len(r.rows)
        values[8]=.4
        cue=dict(source=r.source,producer='cv',grid=session.grid(r),values=values)
        log,_=self.go(POS,support=cue)
        self.assertEqual(log['body']['config']['rule'],'certificate')
        self.assertEqual(len(session.validate(self.t,self.ar,self.video,log,support=cue)),1)
        for k,v in (('source','x'),('values',values[:-1]),('grid','y'),('values',[True]*len(values))):
            self.assertRaises(ValueError,self.go,POS,support=dict(cue,**{k:v}))
        self.assertRaises(ValueError,session.validate,self.t,self.ar,self.video,log)

    def test_mismatch_and_changed_turn(self):
        import copy
        log,_=self.go(POS)
        for area,k,v in [('photo','rgb','a'*64),('at','pts',17),('observation','producer','other')]:
            z=copy.deepcopy(log)
            z['body']['receipts'][0][area][k]=v
            z['sha']=signature(z['body'])
            self.assertRaises(ValueError,session.validate,self.t,self.ar,self.video,z)
        self.t.ask('这次有没有摸耳朵？')
        self.assertRaises(ValueError,session.validate,self.t,self.ar,self.video,log)
        self.assertRaises(ValueError,self.go,NEG)

    def test_reject_modified_picture(self):
        def replace_pic(img):
            img[:]=0
            return NEG
        self.assertRaises(ValueError,session.run,self.t,self.root,self.root,replace_pic)
        self.video.write_bytes(b'changed source')
        self.assertRaises(ValueError,self.go,POS)

    def test_reject_changed_scope(self):
        def change(img):
            self.t.ask('上一周的呢')
            return POS
        self.assertRaises(ValueError,session.run,self.t,self.root,self.root,change)
