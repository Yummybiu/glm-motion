from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
import json
from unittest import TestCase,skipUnless
import unittest

import review_walk as walk
import review_seek as seek
import test_review_session as fixture
import test_earlier_instant as still
from library_session import Collection,Request,text
from test_look_session import FIND,DURATION
from request_journal import signature,dumps
from evidence_origin import Binding
from claim_reader import receipt,key
from test_prior_candidate import POINTS


@skipUnless(find_spec('av') and find_spec('cv2'),'video replay requires PyAV and OpenCV')
class Walk(TestCase):
    def setUp(self):
        f=fixture.Replay()
        self.f=f
        self.addCleanup(f.doCleanups)
        f.setUp()
        r=f.e.reel
        self.bind=Binding(r.record()['checksum'],r.source,f.ar.version,seek._grid(f.ar),
                          '1'*64,'2'*64,'offline',24)
        self.clock=seek.build(f.video,f.ar)
        self.group=Collection([f.e])
        self.q=DURATION.replace('20','3')
        self.by=dict(duration={},phone={},gap={},action_id='phone',gap_id='none')

    def source(self,r):
        v=self.bind.open(r,self.f.ar,self.f.video,self.clock,signature(self.clock))
        return v,self.bind,lambda i:None,'none'

    def readers(self):
        def read(im):
            self.by['duration'][key(im)]=fixture.NEG
            return fixture.NEG
        def see(im,q,mode):
            r=receipt('phone',key(im),q,mode,still.YES)
            self.by['phone'][key(im)]=r
            return r
        return read,see,'phone',lambda rgb:self.fail('unexpected extra request'),'none'

    def ask(self,*,length=None,previous=None,extra=None):
        return walk.run(self.group,None,FIND,length or self.q,self.source,self.readers,
                        previous=previous,extra=extra)

    def test_reuse_selected_event(self):
        base=self.ask()
        self.assertEqual(base['status'],'reviewed')
        self.assertIsNone(base['supplement'])
        x=self.ask(previous=walk.PREVIOUS)
        self.assertEqual(x['status'],'earlier_unconfirmed')
        self.assertIsNone(x['supplement'])
        self.assertEqual(x['duration'],base['duration'])
        for q in (walk.earlier.QUESTION,walk.earlier_instant.QUESTION):
            y=self.ask(previous=walk.PREVIOUS,extra=q)
            self.assertEqual(y['anchor']['location']['media_frame'],24)
            self.assertEqual(y['anchor']['place'],y['conversation']['history'][-1]['place'])
            self.assertEqual(y['duration'],x['duration'])
            self.assertEqual(y['supplement']['body']['question'],q)
            self.assertEqual(y['logical']['earlier'],dict(images=1,rows=2))
            self.assertEqual(y['seek_count'],2+y['logical']['duration']['images'])
            self.assertGreaterEqual(y['decoded'],y['seek_count'])
            self.assertIn('手机',''.join(walk.describe(y)))
            bad=deepcopy(y)
            bad['anchor']['location']['media_frame']=23
            self.assertRaises(ValueError,list,walk.describe(bad))

    def test_no_anchor_does_not_load_model(self):
        def fail(*args):self.fail('a failed search must not load a reader or open media')
        log=walk.run(self.group,None,text(Request('D','gt',120)),self.q,fail,fail,
                     previous=walk.PREVIOUS,extra=walk.earlier.QUESTION)
        self.assertEqual((log['status'],log['seek_count']),('no_anchor',0))
        self.assertIsNone(log['duration'])
        self.assertIn('没有执行',''.join(walk.describe(log)))

    def test_reject(self):
        for k in (dict(length=walk.PREVIOUS),dict(extra='给个大概位置'),dict(previous='前一次')):
            self.assertRaises(ValueError,self.ask,**k)
        self.assertRaises(ValueError,walk._stored,{})
        info={'revision':'pose','locations':[dict(binding=self.bind.fingerprint,
            index=2,frame=6,past=4,points=list(map(list,POINTS)),revision='pose')]}
        get,revision=walk._forecasts(info,self.bind)
        self.assertEqual(revision,'pose')
        self.assertIsNone(get(0))
        self.assertEqual(get(2).past,4)
        self.assertRaises(ValueError,walk._forecasts,info,replace(self.bind,reader='other'))
        bad=deepcopy(info)
        bad['locations']*=2
        self.assertRaises(ValueError,walk._forecasts,bad,self.bind)

    def test_real_cli_roundtrip(self):
        log=self.ask(previous=walk.PREVIOUS,extra=walk.earlier.QUESTION)
        x=self.f.e
        root=self.f.root
        def put(name,u):
            (root/name).write_text(dumps(u),encoding='utf8')
        x.timeline.write(root/'K.schedule.json')
        for s,u in [('reel',x.reel),('areas',x.source._data.scores),('checks',x.source._data)]:
            put('K.'+s+'.json',u.record())
        put('K.clock.json',self.clock)
        put('bindings.json',dict(K=dict(clock=signature(self.clock),binding=self.bind.body(),
                                         stamp=self.bind.fingerprint)))
        put('observations.json',self.by)
        args=[str(root),FIND,self.q,'--media',str(root),'--archives',str(root),'--clocks',str(root),
              '--sources',str(root/'bindings.json'),'--recorded',str(root/'observations.json'),
              '--previous',walk.PREVIOUS,'--extra',walk.earlier.QUESTION]
        capture=StringIO()
        with redirect_stdout(capture):walk.main(args+['--json'])
        self.assertEqual(dumps(json.loads(capture.getvalue())),dumps(dict(readout='recorded',result=log)))
        capture=StringIO()
        with redirect_stdout(capture):walk.main(args)
        self.assertIn('复查使用已存判读',capture.getvalue())
        put('observations.json',dict(self.by,phone={}))
        self.assertRaises(ValueError,walk.main,args)


if __name__=='__main__':unittest.main()
