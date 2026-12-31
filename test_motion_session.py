import copy
from dataclasses import replace
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from break_plan import Goal
from motion_events import Sample, Reel, Proposal, leaders, windows
from motion_session import Library, Session, load_reels, parse, human
from request_journal import signature


HEAD = '找出我放下哑铃后、再拿起来之前，手碰到头脸的那次。'
LONG = '这次真的连续休息了至少 20 秒吗？中途拿起来过也算中断。'
PREV = '那找前一次拿手机的间歇。'


def reel(clip='A', states='HFFHFFHFFH', head=None, phone=None):
    if head is None:
        head = {8: 8}
    if phone is None:
        phone = {1: 9, 4: 5, 8: 12}
    rows = tuple(Sample(i*3+100, 8+i*12, dict(H=1, F=-1, U=0)[s],
                        head.get(i, -1), phone.get(i, -1)) for i, s in enumerate(states))
    return Reel(clip, clip+'.mp4', signature(clip), 'a'*64, 24, 2, 8, 24*30, 100, rows)


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.r = reel()
        self.l = Library([self.r])
        self.s = Session(self.l)

    def test_seek_then_duration_then_previous(self):
        self.s = Session(self.l, check_previous=False)
        q = self.s.ask(HEAD)
        one = q['matches'][0]
        self.assertEqual(one['evidence']['action'], dict(frame=124, media_frame=24, held=-1,
                         pts=104, step=2, clock=24, tick=912, seconds=38., playback=8.))
        self.assertEqual(one['duration_ticks'], [24, 72])
        self.assertEqual(self.s.current.candidate.frames, (118,121,124,124,127))
        d = self.s.ask(LONG)
        self.assertEqual(d['event'], one)
        self.assertEqual(d['result'], 'exclude')
        self.assertIn('未逐帧', human(d))
        p = self.s.ask(PREV)
        self.assertEqual(p['earlier_than'], one['interval'])
        self.assertEqual(p['matches'][0]['evidence']['action']['frame'], 112)
        self.assertEqual(self.s.ask(PREV)['matches'][0]['evidence']['action']['frame'], 103)
        old = self.s.current
        self.assertEqual(self.s.ask(PREV)['status'], 'no_supported_candidate')
        self.assertIs(self.s.current, old)
        self.assertEqual(self.s.ask('这次至少一秒吗')['result'], 'match')
        self.assertEqual(self.s.ask('这次真的连续休息了至少一秒吗')['result'], 'review')
        self.assertEqual(self.s.ask('这次超过三秒了吗')['result'], 'exclude')
        self.assertEqual(self.s.ask('这次至少3秒吗')['result'], 'review')

    def test_refs(self):
        self.assertEqual(self.r, Reel.load(json.loads(json.dumps(self.r.record()))))
        with tempfile.TemporaryDirectory() as repo:
            p = Path(repo)/'demo.reel.json'
            p.write_text(json.dumps(self.r.record()))
            self.assertEqual(load_reels(repo), load_reels(p))
            self.assertEqual(self.l.key, Library(load_reels(p)).key)
            p.write_text('{}')
            with self.assertRaises(ValueError):
                load_reels(repo)

    def test_bad_evidence(self):
        for mod in (dict(clock=0), dict(step=True), dict(video='../a.mp4'), dict(origin=2),
                    dict(video='a/b'), dict(source='x'), dict(clip='.'), dict(rows=tuple(reversed(self.r.rows)))):
            with self.assertRaises(ValueError):
                replace(self.r, **mod)
        for mod in (dict(held=True), dict(frame=-1), dict(pts=.5), dict(phone=float('nan'))):
            with self.assertRaises(ValueError):
                replace(self.r.rows[0], **mod)
        for change in ('rows', 'clock', 'video', 'source', 'revision', 'first'):
            d = self.r.record()
            d['reel'][change] = 1234
            with self.assertRaises(ValueError):
                Reel.load(d)

    def test_cannot_borrow(self):
        self.s.ask(HEAD)
        p = self.s.current
        for mod in (dict(clip=reel('B')), dict(at=0),
                    dict(window=replace(p.window, gap=123)),
                    dict(clip=replace(self.r, offset=0))):
            with self.assertRaises(ValueError):
                replace(p, **mod)
        with self.assertRaises(ValueError):
            Library([reel('B')]).validate(p)
        with self.assertRaises(ValueError):
            self.l.validate(replace(p, at=7))
        with self.assertRaises(ValueError):
            self.l.find(Goal('phone'), clip='B', before=p)
        with self.assertRaises(ValueError):
            p.test(Goal('phone'))

    def test_duplicate(self):
        for other in (self.r, replace(reel('B'), clip='a'), replace(reel('B'), video='a.mp4'),
                      replace(reel('B'), source=self.r.source), replace(reel('B'), revision='b'*64)):
            with self.assertRaises(ValueError):
                Library([self.r, other])

    def test_gaps_and_clocks(self):
        w, dropped = windows(reel(states='HFUFH'))
        self.assertFalse(w)
        self.assertEqual(dropped[0][2], 'unknown_inside')
        w, dropped = windows(reel(states='HUUUH'))
        self.assertEqual(dropped[0][2], 'no_visible_free_hand_interval')
        w, dropped = windows(reel(states='HUFUUH'))
        self.assertEqual(w[0].unknown_edges, (1, 3, 4))
        self.assertEqual(w[0].bounds.lo, 0)
        self.assertEqual(w[0].bounds.hi, 120)
        self.assertFalse(windows(reel(states='HUUUUFH'))[0])
        b = reel(states='HFFH')
        b = replace(b, rows=tuple(replace(x, pts=y) for x, y in zip(b.rows, [8, 9, 59, 61])))
        self.assertEqual(windows(b)[1][0][2], 'clock_gap')
        w = windows(b, max_gap=5)[0][0]
        self.assertEqual((w.bounds.lo, w.bounds.hi), (100,106))

    def test_branch_explicit(self):
        a,b,c = self.r,reel('B'),reel('C', head={7: 5})
        l = Library([c, b, a])
        self.assertEqual(l.key, Library([a, c, b]).key)
        s = Session(l, k=1, check_previous=False)
        p = s.ask(HEAD)
        self.assertEqual([x['clip'] for x in p['matches']], ['A', 'B'])
        self.assertEqual(p['matched_clips'], 3)
        for q in (PREV, LONG, '选3'):
            with self.assertRaises(ValueError):
                s.ask(q)
        self.assertEqual(s.ask('选2')['event']['clip'], 'B')
        self.assertEqual(s.ask(PREV)['matches'][0]['clip'], 'B')
        self.assertIn('多个结果', human(p))

    def test_tied_times_and_threshold(self):
        s = Session(Library([reel(head={4: 6, 8: 6})]))
        self.assertEqual(len(s.ask(HEAD)['matches']), 2)
        self.assertEqual(s.locate(Goal('head','gt',3))['status'], 'no_supported_candidate')
        self.assertEqual(s.locate(Goal('head','ge',3))['status'], 'duration_unresolved')
        s = Session(Library([reel(head={7: 7, 8: 7})]))
        self.assertIsNone(s.current)
        self.assertEqual(len(s.ask(HEAD)['matches']), 2)
        self.assertIsNone(s.current)

    def test_closed_queries(self):
        for text in ['找出我放下哑铃后再拿起前手碰到耳朵的那次', '那找前一次没拿手机的间歇',
                     '上一次看手机','那次拿手机至少20秒','这次连续休息了二十秒吗','这次至少1 0秒吗',
                     '这次至少1.5秒','上一段握手机且没有拿起','这次不少于2秒且小于三秒','这次至少10秒以下',
                     '找出放下哑铃后再拿起之前右手摸头脸的那次','这次至少§秒', '选0', '前一次看手机',
                     '上一次拿手机超过一分钟', '这次超过三天吗', '这次至少10秒。发给我']:
            with self.assertRaises(ValueError, msg=text):
                parse(text)
        for text in ['这次真休息够了20秒吗','这次至少二十秒吗','那次休息20秒以上吗']:
            self.assertEqual(parse(text), ('duration', ('ge', 20), False))
        self.assertEqual(parse('那次超过半分钟吗')[1], ('gt',30))
        self.assertEqual(parse('上一次手碰头脸')[1], Goal('head'))
        self.assertEqual(parse('检索放下哑铃到重新拿起之间握着手机的片段')[1], Goal('phone'))

    def test_support_is_required_on_both_episodes(self):
        from motion_continuity import support, chain_issues
        self.s.ask(HEAD)
        item = self.s.current
        out = self.s.ask(PREV)
        self.assertEqual(out['status'], 'insufficient_support')
        self.assertFalse(out['matches'])
        self.assertEqual(out['withheld'][0]['evidence']['action']['frame'],112)
        self.assertEqual(out['issues']['current'], ['repeated_before', 'repeated_after'])
        self.assertIn('暂缓', human(out))
        self.assertIs(self.s.current, item)
        with self.assertRaises(ValueError):
            self.s.select(1)
        self.assertEqual(self.s.ask(LONG)['event'],item.as_dict())
        r = reel(states='HHFFHHFFHH', head={7:2}, phone={2:5})
        s = Session(Library([r]))
        s.ask(HEAD)
        current = s.current
        self.assertEqual(s.ask(PREV)['status'], 'selected')
        self.assertTrue(support(s.current).supported)
        with self.assertRaises(ValueError):
            chain_issues(s.current, current)
        with self.assertRaises(ValueError):
            support(s.current, max_gap=True)
        with self.assertRaises(ValueError):
            Session(self.l, check_previous=1)

    def test_no_skip_to_older_supported_episode(self):
        r = reel(states='HHFFHHFHHFFHH', head={10:4}, phone={2:8,6:1})
        s = Session(Library([r]))
        s.ask(HEAD)
        prior = s.ask(PREV)
        self.assertEqual(prior['issues'], dict(previous=['repeated_free'],current=[]))
        self.assertEqual(prior['withheld'][0]['evidence']['action']['frame'],118)
        self.assertEqual(s.current.at,10)
        # A long unobserved gap cannot count as a second adjacent holding.
        r = replace(r, rows=tuple(replace(x,pts=x.pts+80*(j>0)) for j,x in enumerate(r.rows)))
        from motion_continuity import support
        proposal = Library([r]).find(Goal('phone')).rows[0]
        self.assertEqual(support(proposal).issues, ('repeated_before',))

    def test_invalid_follow_up_does_not_change_focus(self):
        self.s.ask(HEAD)
        original = self.s.current
        with self.assertRaises(ValueError):
            self.s.ask('找我左耳的那段')
        self.assertIs(self.s.current, original)
        self.assertEqual(self.s.ask(LONG)['event'], original.as_dict())


if __name__ == '__main__':
    unittest.main()
