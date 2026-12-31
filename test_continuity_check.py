from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from break_plan import Goal
from contact_check import AreaIndex, CheckedSession
from continuity_check import (Schedule, WristReader, probe, check_turn, validate_pixels,
                              _state, POLICIES)
from episode_video import Archive, write_archive, digest, SIZE
from evidence_thread import EvidenceThread
from motion_events import Sample, Reel, Proposal, windows
from test_contact_check import checked
from test_region_session import sample, FIND, DURATION

POS = [[3.,1.,32],[0.,3.,33]]
NEG = [[1.,3.,33],[3.,1.,32]]
SPLIT = [POS[0],NEG[1]]


def data():
    r = Reel('K','K.mp4','a'*64,'b'*64,10,1,7,500,40,
             tuple(Sample(40+t,7+t,1 if t in (0,300) else -1,0.,0.) for t in range(0,301,10)))
    return Proposal(r,windows(r)[0][0],3,'head')


def grid(p, start=15):
    return Schedule(p.clip.source,10,1,((0,7),)+tuple((t,7+t) for t in range(start,300,10)))


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.p = data()
        self.plan = Goal('head','ge',20)
        self.phase = grid(self.p)

    def test_action_and_anywhere_differ(self):
        result = probe(self.p,self.plan,self.phase,lambda x:[None,POS],budget=1)
        self.assertEqual(result['reads'],1)
        self.assertEqual(result['observations'][0]['at']['frame'],75)
        self.assertEqual(result['upper_ticks'],dict(around_action=35,anywhere=265))
        self.assertEqual(result['conditional'],dict(around_action='exclude',anywhere='review'))
        self.assertFalse(result['continuity_verified'])
        self.assertEqual(result['decoder_rows'],2)

    def test_missing_is_charged_and_two_negatives_never_confirm(self):
        for v in ([None,None],[NEG,None],[SPLIT,NEG],[NEG,NEG]):
            seen = []
            def read(u):
                seen.append(u['index'])
                u['index'] = 9999
                return v
            r = probe(self.p,self.plan,self.phase,read)
            self.assertEqual(r['reads'],2)
            self.assertEqual(sorted(set(seen)),sorted(o['at']['index'] for o in r['observations']))
            self.assertEqual(r['upper_ticks'],r['prior_upper_ticks'])
            self.assertEqual(r['conditional']['anywhere'],'review')
            self.assertFalse(r['possible_interruption'])
            self.assertEqual(r['observations'][0]['prediction'],-1 if v==[NEG,NEG] else 0)

    def test_second_read_is_adaptive_only_after_observation(self):
        def ask(v):
            calls = []
            def read(o):
                calls.append(o['frame'])
                return [v,NEG]
            result = probe(self.p,self.plan,self.phase,read)
            return result,calls
        yes,a = ask(POS)
        no,b = ask(NEG)
        self.assertEqual(a[0],b[0])
        self.assertNotEqual(a[1],b[1])
        self.assertLess(yes['upper_ticks']['around_action'],no['upper_ticks']['around_action'])
        self.assertEqual(yes['observations'][0]['after'],yes['observations'][1]['before'])

    def test_policy_limits(self):
        for policy in POLICIES:
            result = probe(self.p,self.plan,self.phase,lambda _: [POS,POS],policy=policy)
            self.assertLessEqual(result['reads'],2)
            self.assertLessEqual(result['decoder_rows'],8)
        r = probe(self.p,self.plan,self.phase,lambda _: [POS,POS],policy='split')
        self.assertEqual(r['reads'],1)
        self.assertEqual(r['conditional']['anywhere'],'exclude')
        self.assertEqual(probe(self.p,self.plan,self.phase,lambda x:self.fail(),budget=0)['reads'],0)

    def test_equal_limit_ge_and_gt(self):
        for v,want in [('ge','review'),('gt','exclude')]:
            r = probe(self.p,Goal('head',v,30),self.phase,lambda _:self.fail(),budget=0)
            self.assertEqual(r['conditional']['around_action'],want)
        g = Goal('head','gt',30)
        self.assertEqual(probe(self.p,g,self.phase,lambda _:self.fail())['reads'],0)

    def test_reject_stale_clock(self):
        r = self.phase
        for wrong in [replace(r,clock=5),replace(r,step=True),replace(r,source='d'*64),
                      replace(r,slots=((0,7),(10,18))),replace(r,slots=((0,7),(15,17))),
                      replace(r,slots=((0,7),(16,47))),replace(r,slots=((0,6),)),
                      replace(r,slots=((0,7),(15,22),(12,23)))]:
            with self.assertRaises(ValueError):
                probe(self.p,self.plan,wrong,lambda _:self.fail())

    def test_only_new_strict_interior(self):
        old = grid(self.p, start=10)
        self.assertEqual(probe(self.p,self.plan,old,lambda _:self.fail())['reads'],0)
        edges = replace(old,slots=((0,7),(5,12),(15,22),(280,287),(295,302)))
        r = probe(self.p,self.plan,edges,lambda _:[NEG,NEG])
        self.assertEqual(r['reads'],1)
        self.assertEqual(r['observations'][0]['at']['pts'],22)

    def test_scope_and_order_guards(self):
        for g in [Goal('phone','ge',20),Goal('head','lt',20),Goal('head')]:
            with self.assertRaises(ValueError):
                probe(self.p,g,self.phase,lambda _:self.fail())
        for kw in [dict(budget=True),dict(budget=33),dict(policy='all')]:
            with self.assertRaises(ValueError):
                probe(self.p,self.plan,self.phase,lambda _:self.fail(),**kw)
        self.assertEqual(_state([POS,None]),1)
        self.assertEqual(_state([NEG,SPLIT]),0)
        self.assertEqual(_state([NEG,[[4.,1.,67],NEG[1]]]),0)
        for bad in ([POS],None,[NEG,[[0.,1.,32],NEG[1]]]):
            with self.assertRaises(ValueError):
                _state(bad)

    def test_wrong_turn_or_changed_event(self):
        v = sample()
        runner = EvidenceThread(CheckedSession(AreaIndex([v]),[checked(v)]))
        runner.ask(FIND)
        r = v.reel
        grid0 = Schedule(r.source,r.clock,r.step,tuple((i,8+i*4) for i in range(32)))
        with self.assertRaises(ValueError):
            check_turn(runner,grid0,lambda _:self.fail())
        rec = runner.ask(DURATION.replace('20','3'))
        x = check_turn(runner,grid0,lambda x:[NEG,POS])
        self.assertEqual(x['place'],rec['place'])
        self.assertEqual(x['turn'],2)
        self.assertEqual(x['reads'],1)
        runner.ask('这次有没有摸耳朵？')
        with self.assertRaises(ValueError):
            check_turn(runner,grid0,lambda _:self.fail())

    def test_dispute_is_visible_and_not_ground_truth(self):
        p = self.p
        rows = list(p.clip.rows)
        rows[20] = replace(rows[20],held=1)
        path = tuple(i in (0,30) for i in range(31))
        reel = replace(p.clip,rows=tuple(rows),path=path)
        q = Proposal(reel,windows(reel)[0][0],p.at,p.target)
        x = probe(q,self.plan,self.phase,lambda x:[NEG,NEG],policy='dispute')
        self.assertEqual(x['disputed'][0]['frame'],240)
        self.assertEqual(x['observations'][0]['at']['frame'],235)
        self.assertEqual(x['upper_ticks']['anywhere'],300)


@unittest.skipUnless(all(find_spec(x) for x in ('av','cv2','numpy','PIL')),'video packages missing')
class LocalReview(unittest.TestCase):
    def test_real_clock_pixels_and_rejection(self):
        import av
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'X.mp4'
            with av.open(str(src),'w') as dst:
                v = dst.add_stream('libx264',rate=5)
                v.width = v.height = 64
                for i in range(21):
                    im = np.full((64,64,3),[6*i,i,250-i],dtype=np.uint8)
                    pic = av.VideoFrame.from_ndarray(im,format='bgr24')
                    for packet in v.encode(pic):
                        dst.mux(packet)
                for packet in v.encode():
                    dst.mux(packet)
            with av.open(str(src)) as file:
                tb = Fraction(file.streams.video[0].time_base)
                rows = [(int(x.pts),x.to_ndarray(format='bgr24')) for x in file.decode(video=0)]
            reel = Reel('X',src.name,digest(src),'a'*64,tb.denominator,tb.numerator,rows[0][0],0,0,
                        tuple(Sample(i,rows[i][0],1 if i in (0,20) else -1,3.,0.) for i in range(0,21,5)))
            p = Proposal(reel,windows(reel)[0][0],2,'head')
            info = dict(source=reel.source,clock=reel.clock,width=64,height=64,
                        pose=dict(pts_step=tb.numerator))
            def archive(name, wrong):
                items = []
                for i in (0,6,9,13,16):
                    u = rows[0 if wrong else i][1]
                    buf = cv2.resize(u[:,:,::-1],(SIZE,SIZE),interpolation=cv2.INTER_LINEAR).tobytes()
                    meta = dict(box=[0,0,64,64],rgb=sha256(buf).hexdigest())
                    items.append((i,rows[i][0],(rows[i][0]-reel.origin)*reel.step,{0:(meta,buf)}))
                out = Path(tmp)/(name+'.sqlite')
                write_archive(out,info,items)
                return Archive(out)
            valid,bad = archive('right',False),archive('wrong',True)
            r = probe(p,Goal('head','ge',3),Schedule.from_archive(valid),lambda x:[NEG,None])
            checked = validate_pixels(p,valid,tmp,r['observations'])
            self.assertEqual(len(checked['frames']),2)
            with self.assertRaises(ValueError):
                validate_pixels(p,bad,tmp,r['observations'])
            with self.assertRaises(ValueError):
                validate_pixels(p,valid,tmp,[dict(r['observations'][0],votes=[NEG,NEG])])
            with self.assertRaises(ValueError):
                WristReader(valid,lambda:self.fail())(dict(index=1,media_frame=1,pts=1))
            src.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                validate_pixels(p,valid,tmp,r['observations'])


if __name__ == '__main__':
    unittest.main()
