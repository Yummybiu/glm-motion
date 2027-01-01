from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from unittest import TestCase,skipUnless
import unittest

import earlier_instant as instant
import review_seek as seek
import evidence_origin as eo
from request_journal import signature,dumps
from claim_reader import key,receipt
import test_review_session as fixture

REV='identity-fixture'
YES=[[2,0,-1,-1,-1,32],[0,2,-1,-1,-1,33]]
NO=[[0,2,-1,-1,-1,33],[2,0,-1,-1,-1,32]]


@skipUnless(find_spec('av') and find_spec('cv2'),'video replay requires PyAV and OpenCV')
class Earlier(TestCase):
    def setUp(self):
        f=fixture.Replay()
        self.f=f
        self.addCleanup(f.doCleanups)
        f.setUp()
        r=f.e.reel
        self.binding=eo.Binding(r.record()['checksum'],r.source,f.ar.version,seek._grid(f.ar),
                                '1'*64,'2'*64,'offline',24)
        c=seek.build(f.video,f.ar)
        self.v=self.binding.open(r,f.ar,f.video,c,signature(c))
        self.bank={}

    def do(self,rows=YES,limit=2):
        def read(rgb,q,kind):
            self.assertEqual((q,kind),('phone','binary'))
            tag=(key(rgb),q,kind)
            self.bank[tag]=receipt(REV,*tag,rows)
            return self.bank[tag]
        return instant.inspect(self.f.t,self.v,self.binding,instant.QUESTION,read,REV,budget=limit)

    def verify(self,log,limit=2):
        return instant.verify(self.f.t,self.v,self.binding,instant.QUESTION,
                              lambda *args:self.bank[args],REV,log,budget=limit)

    def test_receipt_reseeks_source_without_moving_context(self):
        old=dumps(self.f.t.transcript())
        log,pics=self.do()
        b=log['body']
        self.assertEqual((b['status'],b['images'],b['rows']),('instant_supported',1,2))
        self.assertEqual(b['hit']['index'],3)
        self.assertEqual(b['hit']['location']['media_frame'],9)
        self.assertEqual(b['earlier_than']['index'],6)
        self.assertFalse(b['interval_confirmed'] or b['continuity_confirmed'])
        self.assertEqual(b['hit']['pixels'],key(pics[3]))
        self.assertEqual(key(self.verify(log)[3]),key(pics[3]))
        self.assertEqual(old,dumps(self.f.t.transcript()))

    def test_no_inference_from_a_rejected_moment(self):
        log,pics=self.do(NO)
        self.assertIsNone(log['body']['hit'])
        self.assertEqual(log['body']['status'],'unconfirmed')
        self.assertEqual(set(self.verify(log)),set(pics))

    def test_budget_and_recomputed_digest_are_insufficient(self):
        log,pics=self.do(limit=1)
        self.assertEqual(len(pics),1)
        self.assertRaises(ValueError,self.verify,log)
        for k,v in [('images',0),('reader','wrong'),('interval_confirmed',True),('hit',None)]:
            fake=deepcopy(log)
            fake['body'][k]=v
            fake['checksum']=signature(fake['body'])
            self.assertRaises(ValueError,self.verify,fake,1)
        self.bank.clear()
        self.assertRaises(ValueError,self.verify,log,1)

    def test_condition_must_not_be_dropped(self):
        args=(self.f.t,self.v,self.binding)
        for question in ('那找前一次拿手机的间歇','手机',None,'',instant.QUESTION+'继续'):
            self.assertRaises(ValueError,instant.plan,*args,question)
        self.assertRaises(ValueError,instant.plan,None,self.v,self.binding,instant.QUESTION)
        self.assertRaises(ValueError,instant.plan,self.f.t,self.v,
                          replace(self.binding,video='0'*64),instant.QUESTION)
        self.assertRaises(ValueError,instant.inspect,*args,instant.QUESTION,None,REV)

    def test_forged_photo_or_modified_image(self):
        args=(self.f.t,self.v,self.binding,instant.QUESTION)
        def shifted(img,q,mode):return receipt(REV,'0'*64,q,mode,YES)
        def changed(img,q,mode):
            r=receipt(REV,key(img),q,mode,YES)
            img[0,0,0]^=1
            return r
        for read in (shifted,changed):
            self.assertRaises(ValueError,instant.inspect,*args,read,REV)

    def test_reject_changed_context(self):
        t=self.f.t
        def distract(img,q,mode):
            t.ask('我上周一的录像呢？')
            return receipt(REV,key(img),q,mode,YES)
        self.assertRaises(ValueError,instant.inspect,t,self.v,self.binding,instant.QUESTION,distract,REV)


if __name__=='__main__':unittest.main()
