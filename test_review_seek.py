from copy import deepcopy
from importlib.util import find_spec
from unittest import TestCase,skipUnless
from unittest.mock import patch

import numpy as np
from request_journal import signature
import hand_evidence as he
import review_seek as seek
import seek_followup as sf
import test_review_session as fixture


@skipUnless(find_spec('av') and find_spec('cv2'),'video packages missing')
class JumpTests(TestCase):
    def setUp(self):
        self.f=fixture.Replay()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.ar,self.src=self.f.ar,self.f.video
        self.table=seek.build(self.src,self.ar)
        self.key=signature(self.table)
        self.v=seek.Video(self.src,self.ar,self.table,self.key)

    def test_roundtrip(self):
        path=self.f.root/'clock.json'
        self.assertEqual(self.key,seek.save(path,self.table))
        v=seek.Video(self.src,self.ar,path,self.key)
        with self.assertRaises(FileExistsError):
            seek.save(path,self.table)
        order=(len(self.ar.rows)-1,0,8,2,7)
        baseline=he.decode(self.src,self.ar,order)
        for i in order:
            row,pixels,bgr=v.read(i,whole=True)
            self.assertEqual(row,baseline[i][0])
            self.assertTrue(np.array_equal(pixels,baseline[i][1]))
            self.assertEqual(bgr.shape,(72,72,3))
        self.assertEqual([x['index']for x in v.history],list(order))

    def test_fallback(self):
        t=deepcopy(self.table)
        t['rows'][5][2]=None
        v=seek.Video(self.src,self.ar,t,signature(t))
        z,rgb=v.read(5)
        self.assertEqual(z,he.decode(self.src,self.ar,[5])[5][0])
        self.assertTrue(v.history[-1]['fallback'])
        self.assertEqual(v.history[-1]['decoded'],z['frame']+1)

    def test_ffmpeg_seek_miss(self):
        actual=self.v._get
        def fail(i,ctr,fast):
            if fast:
                ctr[0]+=2
                raise OSError('cannot jump')
            return actual(i,ctr,fast)
        with patch.object(self.v,'_get',fail):
            z,p=self.v.read(3)
            self.assertEqual(z,he.decode(self.src,self.ar,[3])[3][0])
            self.assertEqual(self.v.history[-1]['decoded'],z['frame']+3)

    def test_wrong_grid_and_bad_key(self):
        for i in (-1,True,0.0,100):
            self.assertRaises(ValueError,self.v.read,i)
        self.assertRaises(ValueError,seek.Video,self.src,self.ar,self.table,'0'*64)
        for j in (0,1,2,3):
            t=deepcopy(self.table)
            t['rows'][1][j]=10**8
            self.assertRaises(ValueError,seek.Video,self.src,self.ar,t,signature(t))
        self.ar.rows[0]['frame']=7
        self.assertRaises(ValueError,self.v.read,0)
        self.assertRaises(ValueError,seek.build,self.src,self.ar)

    def test_wrong_pixels_and_modified_table(self):
        t=deepcopy(self.table)
        t['rows'][4][-1]='5'*64
        self.assertRaises(ValueError,seek.Video,self.src,self.ar,t,self.key)
        other=seek.Video(self.src,self.ar,t,signature(t))
        self.assertRaises(ValueError,other.read,4)
        self.v.read(4)
        self.assertFalse(other.history)

    def test_wrong_recording(self):
        self.src.write_bytes(b'changed')
        self.assertRaises(ValueError,seek.build,self.src,self.ar)
        self.assertRaises(ValueError,self.v.read,2)
        self.assertRaises(ValueError,seek.Video,self.src,self.ar,self.table,self.key)

    def test_equal_trajectory(self):
        for answer in (fixture.POS,fixture.NEG,fixture.UNSURE):
            self.f.begin()
            left,p=self.f.go(answer)
            right,q=sf.run(self.f.t,self.v,lambda _:answer)
            self.assertEqual(left,right)
            self.assertEqual(list(p),list(q))
            self.assertTrue(all(np.array_equal(p[i],q[i])for i in q))
            z=sf.check(self.f.t,self.v,left,lambda _:answer)
            self.assertEqual(list(p),list(z))

    def test_bad_lookup_or_scope(self):
        rec,_=sf.run(self.f.t,self.v,lambda _:fixture.NEG)
        for fn in (None,lambda _:fixture.POS,lambda _:None,{}.__getitem__):
            self.assertRaises(ValueError,sf.check,self.f.t,self.v,rec,fn)
        self.assertRaises(ValueError,sf.check,self.f.t,self.v,rec,lambda _:fixture.NEG,budget=1)
        self.f.begin(limit=20)
        self.assertRaises(ValueError,sf.check,self.f.t,self.v,rec,lambda _:fixture.NEG)
        short,items=sf.run(self.f.t,self.v,lambda _:self.fail('should have stopped'))
        self.assertFalse(items)

    def test_changed_picture_before_return(self):
        mem=[]
        def modify(rgb):
            mem.append(rgb)
            return fixture.NEG
        validate=self.v._check
        def finish():
            validate()
            if mem:
                mem[0][:]=0
        with patch.object(self.v,'_check',finish):
            self.assertRaises(ValueError,sf.run,self.f.t,self.v,modify)
        self.assertEqual(len(mem),1)

    def test_changed_request(self):
        def change(rgb):
            self.f.t.ask('这次有没有摸耳朵？')
            return fixture.NEG
        self.assertRaises(ValueError,sf.run,self.f.t,self.v,change)

    def test_changed_video_during_inference(self):
        def change(rgb):
            self.src.write_bytes(b'changed')
            return fixture.POS
        self.assertRaises(ValueError,sf.run,self.f.t,self.v,change)
