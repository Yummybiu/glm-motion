"""Object verification tests with generated pixels only."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

import hand_evidence as he
import hand_reader as reader


def row(*values):
    return [*values,32+values.index(max(values))]


def evidence():
    frame = [7,3,1,2,-1]
    result = [row(*(frame[k:]+frame[:k])) for k in range(5)]
    for v,w in [(4,-1),(-1,-2),(-2,3),(1,4),(2,2)]:
        result += [row(v,0,-3,-5,-9),row(0,w,-3,-5,-9)]
    return result


class Pictures(unittest.TestCase):
    def test_incomplete(self):
        self.assertEqual(he.layout({},400,360),('missing',()))
        self.assertEqual(he.layout({'1':dict(box=(370,0,400,30))},400,360),
                         ('single',((120,0,400,280),)))
        self.assertEqual(he.layout({'0':dict(box=(0,0,64,64))},96,96),
                         ('single',((0,0,96,96),)))
        self.assertEqual(he.picture(np.zeros((40,60,3),np.uint8),{}),
                         ({'kind':'missing','boxes':[],'rgb':None},None))

    def test_together(self):
        x = {'0':dict(box=[10,20,110,120]),'1':dict(box=(170,80,310,220))}
        self.assertEqual(he.layout(x,640,480),('together',((0,0,330,330),)))
        self.assertEqual(he.layout(x,640,300)[0],'apart')

    def test_bounds_and_types(self):
        for b in [[0,0,1.0,1],[0,0,1,2],[-1,1,1,3],[0,0,65,65],[1,1,1,1],
                  [False,False,4,4],[0,1],None]:
            with self.assertRaises(ValueError):
                he.layout({'0':dict(box=b)},64,64)
        for args in [({'2':{}},100,100),({},10,100),([],100,100),({},False,500)]:
            with self.assertRaises(ValueError):
                he.layout(*args)
        for image in [np.zeros((4,4)),np.zeros((40,40,3),float),None]:
            with self.assertRaises(ValueError):
                he.picture(image,{})

    @unittest.skipUnless(find_spec('cv2'),'video package missing')
    def test_separated_and_channel_order(self):
        x = {'0':dict(box=[815,90,935,210]),'1':dict(box=[5,0,85,80])}
        im = np.empty((400,1000,3),np.uint8)
        im[:,:500] = (2,4,200)
        im[:,500:] = (65,20,5)
        tag,a = he.picture(im,x)
        other,b = he.picture(im,dict(reversed(list(x.items()))))
        self.assertEqual(tag,other)
        self.assertEqual(tag['kind'],'apart')
        self.assertEqual(tag['rgb'],sha256(b.tobytes()).hexdigest())
        self.assertEqual(tag['boxes'],[[0,0,100,100],[800,75,950,225]])
        np.testing.assert_array_equal(a,b)
        self.assertTrue((a[:70]==127).all() and (a[210:]==127).all())
        self.assertTrue((a[70:210,:140]==(200,4,2)).all())
        self.assertTrue((a[70:210,140:]==(5,20,65)).all())


class Decisions(unittest.TestCase):
    def test_rotations_and_disagreement(self):
        info = he.align(evidence())
        for k,v in zip(he.CHOICES,[8,4,2,3]):
            self.assertAlmostEqual(info['rank'][k],v)
        self.assertEqual(info['questions']['phone'],[4,-1])
        self.assertEqual(info['questions']['grip'],[-2,3])
        self.assertTrue(he.decision(info,'phone')['eligible'])
        self.assertTrue(he.decision(info,'phone',gate='rank')['eligible'])
        for g in ['both','mean','rank']:
            self.assertFalse(he.decision(info,'head',gate=g)['eligible'])
        self.assertFalse(he.decision(info,'phone',gate='both')['eligible'])
        self.assertEqual(he.decision(None,'phone')['reason'],'missing_crop')
        info['questions']['grip'] = [1,1]
        for g in ['mean','both','rank']:
            self.assertEqual(he.decision(info,'phone',gate=g)['reason'],'possible_grip')

    def test_no_consent_from_ties_or_nonletters(self):
        v = he.align([[0]*5+[32] for _ in range(15)])
        for g in ['mean','both','rank']:
            self.assertFalse(he.decision(v,'phone',gate=g)['eligible'])
        bad = evidence()
        bad[0][-1] = 151361
        info = he.align(bad)
        self.assertIsNone(info['rank'])
        self.assertEqual(he.decision(info,'phone',gate='rank')['reason'],'invalid_verdict')
        self.assertTrue(he.decision(info,'phone')['eligible'])
        bad[5] = row(0,0,4,0,0)
        self.assertEqual(he.decision(he.align(bad),'phone')['reason'],'invalid_verdict')
        bad[9][-1] = 240
        self.assertEqual(he.decision(he.align(bad),'head')['reason'],'invalid_verdict')

    def test_malformed(self):
        self.assertRaises(ValueError,he.align,evidence()[:-1])
        for item in [[],[1,1,1,1,1,-1],[0,1,0,0,0,32],[True,1,1,1,1,32],
                     [1,1,1,1,1,32.5],[1,1,1,np.nan,1,32],[1,1,1,1,np.inf,32]]:
            with self.assertRaises(ValueError):
                he.align([item]+evidence()[1:])
        x = he.align(evidence())
        self.assertRaises(ValueError,he.decision,x,'ear')
        self.assertRaises(ValueError,he.decision,x,'head',gate='magic')
        x['order'] = 'different'
        self.assertRaises(ValueError,he.decision,x,'head')

    def test_no_surprise_prompts_or_missing_pixels(self):
        p = list(he.prompts())
        self.assertEqual(len(set(n for n,_ in p)),15)
        self.assertEqual(reader.select(n for n,_ in p),p)
        self.assertEqual(reader.select(['phone1','phone0']),[p[6],p[5]])
        for keys in [[],['false'],['rank1','rank1']]:
            self.assertRaises(ValueError,reader.select,keys)
        self.assertEqual(reader.verify(None,None,None),(None,{'images':0,'rows':0}))


@unittest.skipUnless(find_spec('av') and find_spec('cv2'),'video packages missing')
class Replay(unittest.TestCase):
    def test_decode_and_verify(self):
        import av
        from wrist_phase import build
        class Track:
            info = {'kind':'fixed'}
            def __call__(self,i,pts,im):
                if i==3:
                    return None
                v = np.tile([60.,60.,1.],(17,1))
                if i==9:
                    v[9,2] = 0.
                return v
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'X.mp4'
            ar = src.with_suffix('.sqlite')
            with av.open(str(src),'w') as dst:
                v = dst.add_stream('libx264',rate=6)
                v.width = v.height = 128
                for i in range(18):
                    im = np.full((128,128,3),[6*i,i,250-i],dtype=np.uint8)
                    pic = av.VideoFrame.from_ndarray(im,format='bgr24')
                    for packet in v.encode(pic):dst.mux(packet)
                for packet in v.encode():dst.mux(packet)
            build(src,ar,Track())
            a = he.Archive(ar)
            self.assertEqual(he.decode(src,a,[]),{})
            ans = he.decode(src,a,[2,0,1])
            self.assertEqual(set(ans),{0,1,2})
            self.assertIsNone(ans[1][1])
            self.assertEqual(ans[2][0]['kind'],'single')
            self.assertEqual(ans[2][0]['frame'],9)
            self.assertEqual(ans[2][0]['source'],he.digest(src))
            self.assertEqual(ans[2][1].shape,(280,280,3))
            with av.open(str(src)) as c:
                bgr = next(c.decode(video=0)).to_ndarray(format='bgr24')
            x = a.rows[0]
            args = [bgr,a,0,x['frame'],x['pts']]
            self.assertEqual(he.verify_frame(*args)[0],ans[0][0])
            for j,bad in enumerate([255-bgr,None,-1,x['frame']+1,x['pts']+1]):
                with self.assertRaises(ValueError):
                    he.verify_frame(*args[:j],bad,*args[j+1:])
            for indices in [[True],[0,0],[-1],[4]]:
                self.assertRaises(ValueError,he.decode,src,a,indices)
            self.assertRaises(ValueError,he.decode,ar,a,[0])


if __name__=='__main__':
    unittest.main()
