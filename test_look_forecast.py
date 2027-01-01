from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from look_forecast import build, past_grid, histories, write, read, baseline
from test_look_session import example


def sample():
    r=example().reel
    return replace(r,clock=30,step=1,origin=0,rows=tuple(
        replace(v,pts=i*30,frame=r.first+i*30) for i,v in enumerate(r.rows)))


def histories_data(r):
    pts=list(range(3,r.rows[-1].pts,6))
    v=np.ones((len(pts),17,3))
    v[:,:,:2]=np.random.default_rng(2027).random((len(pts),17,2))*[630,355]
    return pts, v


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.r=sample()
        self.t,self.x=histories_data(self.r)

    def test_past_grid(self):
        t=list(range(self.r.rows[-1].pts+1))
        a=list(range(0,len(t),30))
        self.assertEqual(past_grid(t,a,30),tuple(self.t))
        self.assertEqual(past_grid([0,5,20,30],[0,30],30),(2,))
        self.assertEqual(past_grid([0,6,20,30],[0,30],30),(1,2))
        self.assertEqual(past_grid([-9,0,9],[-9,9],10),(1,))
        with self.assertRaises(ValueError):
            past_grid(t,[t[-1]+1],30)
        with self.assertRaises(ValueError):
            past_grid(t,a,0)

    def test_forecast_packet(self):
        h=list(histories(self.r,self.t,self.x))
        self.assertIsNone(h[0])
        self.assertEqual(len(h[1].poses),5)
        self.assertEqual(len(h[-1].poses),16)
        np.testing.assert_array_equal(h[-1].poses,self.x[-16:])
        self.assertAlmostEqual(h[-1].ahead,.1)
        self.assertEqual(h[2].times[-2],-.2)
        with self.assertRaises(ValueError):
            h[1].poses[0,0,0]=10
        a,b=baseline(h[3])
        np.testing.assert_allclose(b[5:],1.5*a[5:]-.5*h[3].poses[-2,5:,:2])
        np.testing.assert_allclose(b[0]-a[0],(b[5:7]-a[5:7]).mean(0))

    def test_no_future(self):
        def calc(u):
            return build(self.r,self.t,u,'1'*64).schedule
        a=calc(self.x)
        self.x[np.array(self.t)>4*30]=17.25
        b=calc(self.x)
        np.testing.assert_array_equal(a.expected[:3],b.expected[:3])
        np.testing.assert_array_equal(a.affinity[:3,:3],b.affinity[:3,:3])
        self.assertFalse(np.array_equal(a.expected[3:],b.expected[3:]))
        self.t[4]=30
        with self.assertRaises(ValueError):
            calc(self.x)

    def test_custom_model(self):
        def v(pack):
            return np.stack([np.stack(baseline(q))[:,5:] for q in pack])
        def run(callback):
            return build(self.r,self.t,self.x,'1'*64,method='custom',predict=callback,version='2'*64)
        a=run(v)
        b=build(self.r,self.t,self.x,'1'*64)
        self.assertNotEqual(a.producer,b.producer)
        np.testing.assert_array_equal(a.schedule.expected,b.schedule.expected)
        for cb in (lambda h:np.zeros((1,1,1)),lambda h:np.full((len(h),2,17,2),np.nan),
                   lambda h:np.empty((len(h),0,17,2)),False):
            with self.assertRaises(ValueError):
                run(cb)

    def test_stale(self):
        opt=[None if 30<=i<60 else u for i,u in zip(self.t,self.x)]
        z=build(self.r,self.t,opt,'a'*64,method='linear')
        self.assertEqual(z.schedule.seed[0],0.)
        self.assertGreater(z.schedule.seed[1],0.)
        self.assertEqual(z.schedule.expected.shape,(6,1,4))
        h=list(histories(self.r,self.t,opt))
        self.assertIsNone(h[2])
        self.assertEqual(len(h[3].poses),5)
        self.assertEqual(sum(v is not None for v in histories(self.r,[],[])),0)
        a=build(self.r,[],[],'7'*64)
        self.assertTrue((a.schedule.expected==0.).all())

    def test_file(self):
        d=dict(schema='motion-history-v1',source='7'*64,reel=self.r.record()['checksum'],
               pts=self.t,poses=self.x.tolist(),frames=[self.r.first+i for i in self.t])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'h.json'
            write(d,path)
            self.assertEqual(read(self.r,path),d)
            with self.assertRaises(FileExistsError):
                write(d,path)
            with self.assertRaises(ValueError):
                read(replace(self.r,offset=5),path)
            d['frames'][4]=self.r.first+30
            p=Path(temp)/'k.json'
            write(d,p)
            with self.assertRaises(ValueError):
                read(self.r,p)

    def test_invalid_times(self):
        for a,b in [(self.t[:-1],self.x),(self.t[::-1],self.x),([-1],self.x[:1]),
                    ([334],self.x[:1]),([3],np.zeros((1,17,2))),
                    ([3],np.full((1,17,3),np.nan))]:
            with self.assertRaises(ValueError):
                list(histories(self.r,a,b))
