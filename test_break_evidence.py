"""Intervals, source integrity and query constraints on a synthetic video clock."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import break_evidence as ev
from bank_query import _commit
from request_journal import dumps
from test_review_break import review, Fake, make_reader, plan, clock, Q


class Neighbours(unittest.TestCase):
    def setUp(self):
        self.t = list(range(0, 1100, 100))
        self.p = [1, 2, 5, 8, 9]
        self.s = [1, 1] + [-1]*7 + [1, 1]

    def choose(self, **kw):
        return ev.choose(self.t, self.p, self.s, clock_rate=kw.pop('clock_rate', 100),
                         max_step=kw.pop('max_step', 400), **kw)

    def test_exact_comparisons(self):
        for op, n in [('gt', 5), ('ge', 6), ('lt', 9), ('le', 8)]:
            ctx = self.choose(duration=(op, n), policy='context')
            self.assertEqual(ctx['initial']['span_ticks'], [600, 800])
            self.assertEqual(ctx['evidence']['positions'], [0, 3, 5, 7, 10])
            self.assertEqual(ctx['evidence']['span_ticks'], [400, 1000])
            self.assertEqual(ctx['evidence']['duration'], 'review')
            keep = self.choose(duration=(op, n), policy='duration')
            self.assertEqual(keep['evidence']['duration'], 'match')
            self.assertEqual(keep['alternatives'], 16)
            self.assertEqual(keep['duration_ambiguous'], 12)
        self.assertEqual(self.choose(duration=('ge', 6), policy='duration')['evidence']['span_ticks'], [600, 1000])
        self.assertEqual(self.choose(duration=('le', 8), policy='duration')['evidence']['span_ticks'], [400, 800])

    def test_monotone_every_clock(self):
        for steps in itertools.product([1, 2], repeat=7):
            t = [0, *itertools.accumulate(steps)]
            for ps in ([1, 2, 3, 5, 6], [1, 2, 2, 2, 3], [0, 1, 4, 4, 5]):
                l, a, i, b, d = ps
                s = [1 if j <= l or j >= d else -1 for j in range(8)]
                cases = list(ev.variants(t, ps, s, radius=2, max_step=4))
                self.assertEqual(len(cases), len(set(cases)))
                self.assertIn(tuple(ps), cases)
                for x, y, j, z, w in cases:
                    self.assertTrue(x <= l and a <= y <= j == i <= z <= b and w >= d)
                    self.assertLessEqual(max(t[y]-t[x], t[w]-t[z]), 4)
                    self.assertLessEqual(t[z]-t[y], t[b]-t[a])
                    self.assertGreaterEqual(t[w]-t[x], t[d]-t[l])

    def test_holes_and_wrong_states(self):
        self.s[0] = -1
        self.s[3] = 0
        self.assertEqual(self.choose(radius=2)['evidence']['positions'][:3], [1, 2, 5])
        self.t[-1] = 1600
        self.assertEqual(self.choose()['evidence']['positions'][-1], 9)
        self.s[5] = 1
        self.assertEqual(self.choose()['evidence']['disputed_roles'], ['witness'])

    def test_no_radius(self):
        self.assertEqual(self.choose(radius=0)['alternatives'], 1)
        self.assertEqual(self.choose(max_step=100)['alternatives'], 1)

    def test_bad_inputs(self):
        for kw in [dict(clock_rate=True), dict(radius=-1), dict(radius=True), dict(radius=3),
                   dict(policy='unknown'), dict(duration=('lt', 8)), dict(duration=('ge', 7)),
                   dict(duration=('any', 1)), dict(duration=('eq', 7)), dict(duration=('ge', 1.2)),
                   dict(duration='5'), dict(max_step=50)]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.choose(**kw)
        for seq, ix, val in [(self.s, 0, True), (self.s, 3, 2), (self.t, 1, 0),
                             (self.p, 0, 2), (self.p, 1, -1), (self.p, 4, 11)]:
            old = seq[ix]
            seq[ix] = val
            with self.assertRaises(ValueError):
                self.choose()
            seq[ix] = old


class SessionReceipt(unittest.TestCase):
    def make(self, pattern='++-------++', pos=5, text=Q, mode='sign'):
        data = clock(len(pattern))
        targets = {review.spec.TARGETS['head']: ''.join('+' if i == pos else '-' for i in range(len(pattern)))}
        calls = []
        session = review.Session(data, Fake(), object(), _ask=make_reader(pattern, targets, calls))
        ans = session.ask(text, max_views=session.limits['ceiling'], mode=mode, _score=plan())
        return data, json.loads(dumps(ans)), calls

    def test_no_inference(self):
        data, result, calls = self.make()
        before = deepcopy((data, result, calls))
        receipt = ev.attach(data, result)
        self.assertEqual((data, result, calls), before)
        self.assertEqual(receipt['decision'], 'candidate')
        self.assertTrue(receipt['needs_review'])
        self.assertEqual(receipt['new_model_calls'], 0)
        self.assertEqual(receipt['original'], result['candidate']['evidence'])
        self.assertEqual(receipt['evidence']['witness'], receipt['original']['witness'])
        self.assertEqual(receipt['evidence']['before']['point']['frame'], 7)
        self.assertEqual(receipt['evidence']['after']['point']['pts'], 510)
        self.assertEqual(receipt['clock'], data['clock'])

    def test_duration_conditioned_coverage(self):
        data, result, _ = self.make(text=Q+'，整个休息至少六秒。')
        proposal = ev.attach(data, result, policy='context')
        self.assertEqual(proposal['reason'], 'duration_review')
        self.assertEqual(proposal['decision'], 'review')
        guarded = ev.attach(data, result)
        self.assertEqual(guarded, proposal)
        guarded = ev.attach(data, result, policy='duration')
        self.assertEqual(guarded['decision'], 'review')
        self.assertTrue(guarded['sensitive_to_endpoints'])
        self.assertEqual(guarded['comparison']['evidence']['duration'], 'match')
        self.assertEqual(guarded['comparison']['evidence']['span_ticks'], [600, 1000])

    def test_no_inferred_results(self):
        d, r, _ = self.make(pos=-1)
        record = ev.attach(d, r)
        self.assertEqual(record['decision'], 'review')
        self.assertIsNone(record['evidence'])
        self.assertEqual(record['reason'], 'no_confirmed_witness')

    def test_one_frame(self):
        d, r, _ = self.make(pattern='++-++', pos=2)
        chosen = ev.attach(d, r)['comparison']['evidence']
        self.assertEqual(chosen['distinct_frames'], 3)
        self.assertEqual(chosen['positions'], [0, 2, 2, 2, 4])

    def test_preserve_crossed_regrip(self):
        d, r, _ = self.make(pattern='+++++-------+-------+++++', pos=8, mode='smooth')
        answer = ev.attach(d, r)
        self.assertEqual(answer['decision'], 'review')
        self.assertEqual(answer['conflicts'], [d['timeline'][12]['frame']])
        self.assertEqual(answer['reason'], 'original_conflict')

    def test_forged_source(self):
        d, r, _ = self.make()
        for route, value in [
            (('source_id',), '0'*64),
            (('candidate', 'before', 'pts'), 12),
            (('candidate', 'evidence', 'witness', 'views', '1'), 'f'*64),
            (('candidate', 'span_ticks', 1), 1),
            (('plan', 'frames', 0), 2),
            (('outer', 'index'), '7'*64),
            (('outer', 'events', 1, 'hands', '1', 'margin'), 43),
            (('inner', 'question'), 'different'),
            (('decision',), 'review'),
        ]:
            val = deepcopy(r)
            pos = val
            for step in route[:-1]:
                pos = pos[step]
            pos[route[-1]] = value
            with self.subTest(route=route), self.assertRaises(ValueError):
                ev.attach(d, val)

    def test_cli(self):
        d, r, _ = self.make()
        with TemporaryDirectory() as root:
            src, log = (Path(root)/n for n in ('clip.json', 'result.json'))
            _commit(src, d)
            log.write_text(dumps(r), encoding='utf-8')
            stream = io.StringIO()
            with redirect_stdout(stream):
                ev.main(['--index', str(src), '--result', str(log)])
            self.assertEqual(json.loads(stream.getvalue()), ev.attach(d, r))


if __name__ == '__main__':
    unittest.main()
