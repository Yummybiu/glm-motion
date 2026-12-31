from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from episode_video import Archive
from wrist_phase import grid, build, Solo


class PhaseClock(unittest.TestCase):
    def test_jumps_and_noninteger_half(self):
        self.assertEqual(list(grid([7,9,10,11,15,17,29,30],5)),
                         [(0,7,0),(2,10,3),(4,15,8),(6,29,22),(7,30,23)])
        self.assertEqual(list(grid([0,5,50,51,54,55,60],10)),
                         [(0,0,0),(1,5,5),(2,50,50),(5,55,55)])
        self.assertEqual([x[0]for x in grid(range(-30,60),30)],[0,15,45,75])

    def test_reject_bad_stream(self):
        for case in [(0,0),(0,5,1),(2,3.0),(True,False)]:
            with self.assertRaises(ValueError):
                list(grid(case,8))
        for clock in (False,0,3.5):
            with self.assertRaises(ValueError):
                list(grid([0,1],clock))


@unittest.skipUnless(all(find_spec(x) for x in ('av','cv2','numpy')),'video packages missing')
class LocalReview(unittest.TestCase):
    def test_solo_shape_miss_and_origin(self):
        import numpy as np
        class Estimator:
            info = {}
            boxes = [[10,10,110,110]]
            def det(self,frame):return self.boxes
            def pose(self,frame,bboxes):
                return np.full((1,17,2),100.),np.ones((1,17))
        est = Estimator()
        with self.assertRaises(ValueError):
            Solo(est,known_solo=False)
        tracker = Solo(est,known_solo=True)
        im = np.zeros((576,1024,3),np.uint8)
        out = tracker(0,200,im)
        self.assertEqual(out[0].tolist(),[200.,200.,1.])
        self.assertEqual(out.shape,(17,3))
        est.boxes = []
        self.assertIsNone(tracker(1,202,im))
        with self.assertRaises(ValueError):
            tracker(0,200,im)
        with self.assertRaises(ValueError):
            Solo(est,known_solo=True)(1,201,im)
        est.boxes = [[0,0,100,100],[120,120,240,240]]
        with self.assertRaises(ValueError):
            Solo(est,known_solo=True)(0,200,im)

    def test_interleaved_source_with_confidence_gaps(self):
        import av
        import numpy as np
        class Tracker:
            info = {'kind':'fixed'}
            def __call__(self,i,pts,im):
                self.seen.append(i)
                if i==3:return None
                v = np.tile([60.,60.,1.],(17,1))
                if i==9:v[9,2]=0.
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
            tr = Tracker()
            tr.seen = []
            doc = build(src,ar,tr)
            self.assertEqual(tr.seen,[0,3,9,15])
            self.assertEqual(doc['views'],5)
            a = Archive(ar)
            self.assertEqual(a.info['pose']['tracker'],tr.info)
            self.assertEqual([r['tick']/a.clock for r in a.rows],[0.,.5,1.5,2.5])
            self.assertEqual([len(r['hands'])for r in a.rows],[2,0,1,2])
            with self.assertRaises(ValueError):build(src,ar,tr)
            other = src.with_suffix('.other')
            with self.assertRaises(ValueError):build(src,other,tr,max_seconds=1)
            self.assertFalse(other.exists())
            with self.assertRaises(ValueError):build(src,other,lambda *a:None)
            self.assertFalse(other.exists())


if __name__=='__main__':
    unittest.main()
