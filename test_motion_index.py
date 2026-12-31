from dataclasses import replace
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from break_plan import Goal
from motion_events import Reel
from motion_index import assemble, prepare, read_views, score, _template
from motion_replay import export_clip, digest
from motion_session import Library, Session, load_reels
from relation_readout import decide, margins, prompts, options, PRIMARY, CONTROLS
from request_journal import signature


def rotation(score):
    result = []
    for r in range(4):
        values = score[r:] + score[:r]
        result.append(values + [32+values.index(max(values))])
    return result


def metadata():
    return dict(schema='motion-input-v1', clip='demo', video='d.mp4', source='a'*64,
                archive='c'*64, layout='f'*64, pixels='d'*64, step=1, clock=30,
                frames=[[i*30, 128+i*30, 2] for i in range(4)])


def table():
    return dict(head=[rotation([0,5,0,0]),rotation([5,1,1,1]),rotation([1,1,4,0]),
                      rotation([0,5,0,0])],
                phone=[rotation([0,4,2,2]),rotation([1,0,6,0]),rotation([6,0,1,0]),
                       rotation([0,6,0,1])])


class Mapping(unittest.TestCase):
    def test_orders(self):
        for role in PRIMARY+CONTROLS:
            for i, t in enumerate(prompts(role)):
                for j, char in enumerate('ABCD'):
                    self.assertIn(char+'='+options(role)[(j+i)%4],t)
        self.assertEqual(margins(rotation([2,4,3,7])), ((2.,4.,3.,7.), 0))
        values = [[7, 1, 0, 0, 32]]*4
        self.assertEqual(decide(values).state, 'unknown')
        self.assertEqual(decide(values).target, 0)
        self.assertEqual(decide(rotation([2,4,3,7])).state, 'unknown')
        self.assertEqual(decide(rotation([0,5,3,1])).state, 'held')
        self.assertEqual(decide(rotation([0,5,3,1]), fixed='phone').target, 2)
        self.assertEqual(decide(rotation([0,5,3,1]), fixed='head').target, -2)
        self.assertEqual(decide(rotation([6,5,3,1]), fixed='phone').state, 'held')

    def test_invalid_fifth(self):
        for row in ([], [1,2,3,0], [1,2,3,0,32], [1,2,3,0,32.2],
                    [1,2,float('inf'),0,32], [0,1,1,0,True]):
            with self.assertRaises(ValueError):
                margins([row]*4)
        scores = rotation([8,2,1,1])
        scores[0][4] = 100
        self.assertEqual(decide(scores).invalid, 1)
        self.assertEqual(decide(scores).state, 'unknown')

    def test_assemble(self):
        r, stats = assemble(metadata(), table(), 'local')
        self.assertEqual([x.held for x in r.rows], [1, -1, -1, 1])
        self.assertEqual((stats['unknown'], stats['invalid_tokens']), (0, 0))
        lib = Library([r])
        for role,f in [('head', 30), ('phone', 60)]:
            p = lib.find(Goal(role)).rows[0]
            self.assertEqual(p.candidate.action, f)
        w, _ = assemble(metadata(), table(), 'other')
        with self.assertRaises(ValueError):
            Library([w, r])
        self.assertNotEqual(w.revision, r.revision)

    def test_missing(self):
        data, votes = metadata(), table()
        data['frames'][0][2] = 1
        votes['head'][1][0][4] = 101
        votes['head'][2] = rotation([0,9,0,0])
        r, s = assemble(data, votes, 'local')
        self.assertEqual([x.held for x in r.rows], [0,0,0,1])
        self.assertEqual((s['invalid_tokens'], s['incomplete_views'], s['state_disagreements']), (1,1,2))
        self.assertEqual(r.rows[1].head,0.)
        self.assertFalse(Library([r]).find(Goal('head')).rows)

    def test_bad_manifest_or_votes(self):
        for k,v in [('archive','?'),('pixels','-'), ('schema','old'), ('layout','xx'),
                    ('video','../i.mp4'),('frames', [[1,1,2],[2,2,0]])]:
            with self.assertRaises(ValueError):
                _template({**metadata(), k:v})
        for v in [{}, dict(phone=[],head=[]), {**table(), 'ear': []}]:
            with self.assertRaises(ValueError):
                assemble(metadata(),v,'local')


DEPS = all(importlib.util.find_spec(m) for m in ['numpy','cv2','PIL','av'])


@unittest.skipUnless(DEPS, 'requires local video extras')
class LocalFiles(unittest.TestCase):
    def fixture(self, path, *, irregular=False):
        import av
        from episode_video import write_archive
        import hashlib
        import numpy as np
        video, arch, views = (path/'cam.mp4', path/'hands.sqlite', path/'inputs.npz')
        if 'libx264' not in av.codecs_available:
            self.skipTest('no x264')
        with av.open(str(video), 'w') as dst:
            s = dst.add_stream('libx264', rate=4)
            s.width, s.height = 96, 64
            s.options = {'bf':'0'}
            s.time_base = s.codec_context.time_base = Fraction(1, 32)
            for i in range(15):
                f = av.VideoFrame.from_ndarray(np.full((64,96,3), 15*i,np.uint8), format='rgb24')
                f.time_base, f.pts = Fraction(1,32), i*8+(i//3 if irregular else 0)
                for pkt in s.encode(f):
                    dst.mux(pkt)
            for pkt in s.encode():
                dst.mux(pkt)
        with av.open(str(video)) as c:
            t = c.streams.video[0].time_base
            stamps = [f.pts for f in c.decode(video=0)]
        info = dict(source=digest(video), clock=t.denominator, width=96,height=64,
                    pose=dict(pts_step=t.numerator, scale=[96,64], click=[0.5,0.5]))
        pixels = bytes([40, 100, 210])*(112*112)
        pair = (dict(rgb=hashlib.sha256(pixels).hexdigest(), box=[0,0,48,48]),pixels)
        write_archive(arch,info,[(i,stamps[i],(stamps[i]-stamps[0])*t.numerator,
                                  {0:pair,1:pair}) for i in [0,4,8,12]])
        prepare(video,arch,'demo',views)
        return video, arch, views

    def test_video_to_search_and_vfr_replay(self):
        import av
        class Reader:
            def encode(self,ims):
                return len(ims)
            def read(self,t,role,check=None):
                assert t == len(check) == 4
                return table()[role],120
        for is_vfr in [True, False]:
            with tempfile.TemporaryDirectory() as repo:
                root=Path(repo)
                video, arch, views = self.fixture(root,irregular=is_vfr)
                data, pictures = read_views(views)
                self.assertEqual(pictures[2,0,320,:].tolist(),[40,100,210])
                self.assertLess(int(pictures[0,0,0,1]),10)
                self.assertGreater(int(pictures[-1,0,0,1]),150)
                index = root/'demo.reel.json'
                receipt = score(views,index,Reader(),'unit',4)
                self.assertEqual(receipt['cost']['native_check_tokens'],240)
                with self.assertRaises(ValueError):
                    score(views,index,Reader(),'unit',4)
                r, = load_reels(root)
                session = Session(Library([r]))
                session.locate(Goal('head'))
                p = session.current
                self.assertEqual(p.candidate.action,4)
                out = root/'review.mp4'
                record = export_clip(p,root,out,pad=0)
                self.assertEqual(record['review']['sha256'],digest(out))
                self.assertEqual(record['review']['frames'],13)
                self.assertEqual(record['review']['review']['action']['frame'],4)
                self.assertEqual(record['checksum'],signature(record['review']))
                self.check_cli(root)
                with self.assertRaises(ValueError):
                    export_clip(p,root,out)
                with self.assertRaises(ValueError):
                    export_clip(p,root,video)
                video.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    export_clip(p,root,root/'wrong.mp4')
                self.assertFalse((root/'wrong.mp4').exists())

    def check_cli(self, root):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from motion_session import main
        dest = root/'delivered'
        output = StringIO()
        args = ['motion_session.py', str(root), '找出我放下哑铃后再拿起前手碰头脸的那次',
                '这次至少20秒吗', '--media', str(root), '--export', str(dest), '--json']
        with patch('sys.argv', args), redirect_stdout(output):
            main()
        first, follow = [json.loads(v) for v in output.getvalue().splitlines()]
        self.assertEqual(first['replay'], follow['replay'])
        self.assertEqual(first['replay']['file'], 'demo_head_4.mp4')
        self.assertEqual(first['replay']['sha256'], digest(dest/'demo_head_4.mp4'))
        self.assertEqual(len(list(dest.iterdir())), 2)

    def test_modified_pictures(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as repo:
            _,_,views = self.fixture(Path(repo))
            data, pictures = read_views(views)
            pictures[0,0,0,0] ^= 1
            np.savez(views,meta=json.dumps(data),checksum=signature(data),views=pictures)
            with self.assertRaises(ValueError):
                read_views(views)


if __name__ == '__main__':
    unittest.main()
