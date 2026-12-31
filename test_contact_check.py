from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from contact_check import (questions, margins, Checks, assemble, judge,
                           AreaIndex, CheckedSession, describe, dumps)
from test_region_session import sample, FIND, SAME, PREV, DURATION
from region_index import requests


def checked(s, omit=(), vals=(3, -1), rev='c'*64):
    pairs = tuple(None if t is None else tuple(
        None if (i, code) in omit else vals for code in 'ABCD') for i, t in enumerate(s.crops))
    return Checks(s, rev, pairs)


class ConfirmTests(unittest.TestCase):
    def setUp(self):
        self.v = sample()
        self.index = AreaIndex([self.v])

    def test_orders(self):
        self.assertEqual(len(list(questions())), 8)
        out = list(questions('B'))
        self.assertEqual([x[0] for x in out], ['B0', 'B1'])
        self.assertIn('下颌', out[0][1])
        self.assertIn('A=否', out[1][1])
        for bad in ('', 'AA', 'V'):
            with self.assertRaises(ValueError):
                list(questions(bad))

    def test_score_is_semantic(self):
        a = [7, 4, 3, 0, 0, 32]
        b = [4, 3, 1, 0, 1, 32]
        self.assertEqual(margins([a, b]), (3, -1))
        self.assertEqual(margins([b, a]), (1, -3))
        self.assertIsNone(margins([a, b[:-1]+[912]]))
        for bad in ([a], [a, b[:5]], [b, a[:-1]+[33]], [a, [3, 2, 1, 0, float('nan'), 32]]):
            with self.assertRaises(ValueError):
                margins(bad)

    def test_policies(self):
        self.assertTrue(judge(1., (2, -1))['eligible'])
        self.assertFalse(judge(1., (2, -2))['eligible'])
        self.assertFalse(judge(1., (2, -1), policy='both')['eligible'])
        self.assertTrue(judge(4., None, policy='margin', cutoff=4.)['eligible'])
        self.assertFalse(judge(2., None)['eligible'])
        for bad in [dict(policy='rank'), dict(policy='mean', cutoff=1), dict(policy='margin'),
                    dict(policy='margin', cutoff=-1), dict(policy='margin', cutoff=float('nan'))]:
            with self.assertRaises(ValueError):
                judge(1, None, **bad)

    def test_no_retry(self):
        # The stronger mouth match fails. The weaker one in a different
        # episode passes. Do not retry until a verifier happens to say yes.
        s = CheckedSession(self.index, [checked(self.v, [(4, 'B')])])
        q = s.ask(FIND.replace('耳朵或太阳穴', '嘴、下巴或下颌'))
        self.assertIsNone(s.current)
        self.assertEqual(q['status'], 'review_required')
        self.assertIn('不推荐', describe(q))
        self.assertEqual(q['matches'], [])
        self.assertEqual(len(q['withheld']), 1)
        self.assertEqual(s.respond('选1')['status'], 'invalid_selection')
        self.assertEqual(s.respond(DURATION)['status'], 'select_one_first')

    def test_same_rest(self):
        s = CheckedSession(self.index, [checked(self.v, [(7, 'B')])])
        self.assertTrue(s.ask(FIND)['check']['eligible'])
        first = s.current
        q = s.ask(SAME)
        self.assertEqual(q['status'], 'review_required')
        self.assertEqual(s.current, first)
        self.assertIn('仍以', describe(q))
        self.assertEqual(s.ask(DURATION)['result'], 'exclude')
        self.assertEqual(s.ask(PREV)['status'], 'selected')
        self.assertEqual(s.current.at, 3)

    def test_previous_declined(self):
        s = CheckedSession(self.index, [checked(self.v, [(2, 'A')])])
        s.ask(FIND)
        first = s.current
        q = s.ask('那找前一次手碰过额头、头顶、头发或后脑的间歇')
        self.assertEqual(q['status'], 'review_required')
        self.assertEqual(first, s.current)
        self.assertEqual(s.ask(PREV)['status'], 'selected')

    def test_tied_clips_or_positions(self):
        for scores in [[sample(tie=True)], [sample(), sample('J')]]:
            s = CheckedSession(AreaIndex(scores), list(map(checked, scores)))
            q = s.ask(FIND)
            self.assertEqual(q['check']['reason'], 'tie')
            self.assertEqual(q['matches'], [])
            self.assertEqual(len(q['withheld']), 2)
            self.assertIsNone(s.current)
            self.assertEqual(s.respond('选2')['status'], 'invalid_selection')

    def test_threshold_uses_no_extra_check(self):
        s = CheckedSession(self.index, policy='margin', cutoff=7.)
        self.assertTrue(s.ask(FIND)['check']['eligible'])
        self.assertFalse(s.ask(SAME)['check']['eligible'])
        self.assertEqual(s.current.at, 8)
        self.assertEqual(s.respond('是不是一定握住')['status'], 'unsupported_request')

    def test_checks_cannot_drift(self):
        x = checked(self.v)
        doc = json.loads(dumps(x.record()))
        self.assertEqual(Checks.load(self.v, doc), x)
        doc['body']['rows'][2][0] += 1
        with self.assertRaises(ValueError):
            Checks.load(self.v, doc)
        with self.assertRaises(ValueError):
            Checks.load(sample('J'), x.record())
        with self.assertRaises(ValueError):
            replace(x, values=x.values[:-1])
        with self.assertRaises(ValueError):
            checked(self.v, vals=(2, float('inf')))
        with self.assertRaises(ValueError):
            checked(self.v, vals=(True, False))
        with self.assertRaises(ValueError):
            CheckedSession(self.index, [checked(sample('J'))])
        for records in [[], [x, x]]:
            with self.assertRaises(ValueError):
                CheckedSession(self.index, records)
        y = sample('J')
        with self.assertRaises(ValueError):
            CheckedSession(AreaIndex([self.v, y]), [x, checked(y, rev='d'*64)])

    def test_assemble(self):
        v = self.v.reel
        rows = [[r.frame-v.first, r.pts, None, None] for r in v.rows]
        rows[8][2:] = [[2, 3, 280], 'f'*64]
        hdr = dict(layout='e'*64, source=v.source, clock=v.clock, step=v.step, timeline=rows)
        a = [4, 2, 0, 0, 0, 32]
        b = [1, 3, 0, 0, 0, 33]
        rank = [[int(c == 'D') for c in order]+[order.index('D')+32] for order, _ in requests()]
        row = rank+[a, b]*4
        c = assemble(v, hdr, [row], 'model')
        self.assertEqual(c.values[8][3], (2, 2))
        self.assertIsNone(c.values[7])
        self.assertTrue(CheckedSession(AreaIndex([c.scores]), [c]).ask(FIND)['check']['eligible'])
        for bad in ([], [row, row], [row[:-1]]):
            with self.assertRaises(ValueError):
                assemble(v, hdr, bad, 'model')

    def test_open(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            for name, obj in [('areas', self.v), ('checks', checked(self.v)), ('reel', self.v.reel)]:
                (f/('K.'+name+'.json')).write_text(dumps(obj.record()), encoding='utf-8')
            s = CheckedSession.open(f, f)
            self.assertEqual(s.ask(FIND)['check']['yes_minus_no'], [3, -1])
            self.assertEqual(s.ask(SAME)['status'], 'selected')
            self.assertEqual(s.current.at, 7)
            self.assertEqual(CheckedSession.open(f, f, policy='both').ask(FIND)['matches'], [])
