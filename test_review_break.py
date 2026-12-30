"""No weights or private files needed."""
from copy import deepcopy
from itertools import product
import json
import math
from statistics import median
import unittest

import review_break as review
from bank_query import analyze
from bank_timeline import finish
from test_bank_query import Fake, YES, NO
from test_bank_timeline import clock
from test_break_slots import mock_rows, Q, P
from request_journal import dumps, signature

TIE = ((3., -1., 32), (3., -1., 32))
WEAK = ((4., 0., 32), (1., 0., 32))
OUT = ((0., 0., 35), (0., 0., 35))
MAP = {'-': NO, '+': YES, '?': TIE, '~': WEAK, '!': OUT}


def points(data, states, positions=None):
    ids = positions if positions is not None else [v['frame'] for v in data['timeline']]
    assert len(states) == len(ids)
    selected = [r for r in data['timeline'] if r['frame'] in ids]
    raw = {u: MAP[c] for r, c in zip(selected, states) for u in r['views'].values()}
    return analyze(data, raw, frames=ids)['events']


def make_reader(outer, lookup, calls):
    def ask(data, reader, bank, question, frames, *, max_views):
        calls.append((question, tuple(frames), max_views))
        table = outer if question == review.spec.GRIP else lookup[question]
        s = ''.join(t for t, row in zip(table, data['timeline']) if row['frame'] in frames)
        cost = review.select.quote(data, frames)
        return dict(index=signature(data), events=points(data, s, frames), budget=cost, question=question,
                    request=signature((question, frames)), total_prefills=cost['query_prefills'],
                    visual_encoder_calls=0)
    return ask


def plan(goal='head', **kw):
    def score(reader, rows):
        return dict(values=mock_rows(rows, target=goal, **kw), prompts=['x']*len(rows), padded=len(rows)*42)
    return score


class Decode(unittest.TestCase):
    def test_exhaustive_path(self):
        for n in range(1, 6):
            for x in product((-3., .2, 2.), repeat=n):
                locks = [v == 2. for v in x]
                for fee in (0., .4, 2.):
                    def score(p):
                        if any(a and not b for a, b in zip(locks, p)):
                            return -math.inf
                        k = max(1e-6, median(abs(y) for y in x))
                        votes = sum(math.tanh(v/k)*(i-.5) for v, i in zip(x, p))
                        return votes-fee*sum(a != b for a, b in zip(p, p[1:]))
                    got = review.paths(x, locks, cost=fee)
                    self.assertAlmostEqual(score(got), max(map(score, product((0, 1), repeat=n))))

    def test_invalid(self):
        for x, pin in [([], []), ([0], [True]), ([1], []), ([float('nan')], [False]), ([1], [1])]:
            with self.assertRaises(ValueError):
                review.paths(x, pin)

    def test_unknown_internal(self):
        for x in ('?', '!'):
            events = '+-----'+x+'------+'
            d = clock(len(events))
            out = review.propose(d, points(d, events))
            self.assertFalse(out['frames'])
            self.assertEqual(out['blocked'][0]['reason'], 'unknown_inside')

    def test_gap_is_not_filled(self):
        s = '+----------+'
        data = clock(len(s))
        for r in data['timeline'][6:]:
            r['tick'] += 1000
            r['pts'] += 100
        out = review.propose(data, points(data, s))
        self.assertFalse(out['frames'])
        self.assertEqual(out['blocked'][0]['reason'], 'clock_gap')

    def test_inferred_does_not_create_yes(self):
        s = '+-+'
        d = clock(len(s))
        p = review.propose(d, points(d, s))
        self.assertTrue(p['inferred'])
        self.assertFalse(p['frames'])

    def test_hidden_regrip(self):
        s = '+++++-------+-------+++++'
        d = clock(len(s))
        v = points(d, s)
        free = review.propose(d, v, mode='smooth')
        guard = review.propose(d, v)
        self.assertEqual(len(guard['windows']), 2)
        self.assertNotIn(d['timeline'][12]['frame'], guard['frames'])
        self.assertTrue(free['suppressed'])
        self.assertEqual(len(free['windows']), 1)

    def test_weak_positive_audited(self):
        s = '+------~------+'
        d = clock(len(s))
        v = points(d, s)
        old = deepcopy(v)
        w = review.propose(d, v)['frames']
        hit = review.decide(d, v, points(d, '-'*6+'+'+'-'*6, w))['candidate']
        self.assertEqual(hit['conflicts'], [hit['witness']['frame']])
        self.assertIn('witness', hit['disputed_roles'])
        self.assertFalse(hit['two_order_support'])
        self.assertTrue(hit['needs_review'])
        self.assertEqual(v, old)
        self.assertFalse(review.propose(d, v, mode='agreement')['frames'])

    def test_agreement_regression(self):
        for s in ('+-----+', '+---+--+', '+-?-+', '+?-?+', '!---+', '+-+', '??'):
            d = clock(len(s))
            v = points(d, s)
            paid = review.propose(d, v, mode='agreement')['frames']
            extra = points(d, '+'+'-'*(len(paid)-1), paid) if paid else []
            a, b = finish(d, v, extra), review.decide(d, v, extra, mode='agreement')
            self.assertEqual(a['reason'], b['reason'])
            if a['candidate']:
                for key in review.ROLES:
                    self.assertEqual(a['candidate'][key], b['candidate'][key])

    def test_no_tie(self):
        s = '+----------+'
        d = clock(len(s))
        v = points(d, s)
        paid = review.propose(d, v)['frames']
        z = review.decide(d, v, points(d, '+--------+', paid))
        self.assertIsNone(z['candidate'])
        self.assertEqual(z['reason'], 'tied_witnesses')

    def test_no_time_shift_or_score_invention(self):
        d = clock(3)
        for change in ('time', 'hand', 'vote', 'score'):
            rows = points(d, '+-+')
            if change == 'time':
                rows[0]['pts'] += 1
            if change == 'hand':
                del rows[0]['hands']['0']
            if change == 'vote':
                rows[0]['hands']['0']['status'] = 'no'
            if change == 'score':
                rows[0]['hands']['0']['margin'] += 1
            with self.assertRaises(ValueError):
                review.propose(d, rows)


class Routing(unittest.TestCase):
    def setUp(self):
        self.data = clock(12)
        self.calls = []
        mapping = {review.spec.TARGETS['head']: '--+---------', review.spec.TARGETS['phone']: '--------+---'}
        self.run = review.Session(self.data, Fake(), object(),
                                  _ask=make_reader('+----------+', mapping, self.calls))
        self.cap = self.run.limits['ceiling']

    def call(self, text=Q, kind='head', **kw):
        return self.run.ask(text, max_views=kw.pop('max_views', self.cap), _score=plan(kind), **kw)

    def test_caches_and_isolation(self):
        a = self.call()
        b = self.call(P, 'phone')
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(b['cost']['outer_hit'])
        self.assertFalse(b['cost']['inner_hit'])
        self.assertNotEqual(a['request'], b['request'])
        self.assertNotEqual(a['candidate']['witness'], b['candidate']['witness'])
        self.assertEqual(len(a['candidate']['evidence']), 5)
        self.assertTrue(a['candidate']['two_order_support'])
        a['outer']['events'].clear()
        c = self.call()
        self.assertEqual(c['request'], a['request'])
        self.assertEqual(c['cost']['image_decoder_rows'], 0)
        self.assertGreater(c['cost']['text_prefill_tokens'], 0)
        self.assertEqual(len(c['outer']['events']), 12)
        self.assertEqual(json.loads(dumps(c))['candidate'], c['candidate'])

    def test_budget_after_cache(self):
        a = self.call()
        q = self.call(max_views=a['cost']['used']-1)
        self.assertIsNone(q['candidate'])
        self.assertEqual(q['reason'], 'insufficient_budget')
        self.assertEqual(q['cost']['newly_computed'], 0)
        self.assertIsNone(q['inner'])
        self.assertNotEqual(a['request'], q['request'])
        self.assertEqual(len(self.calls), 2)

    def test_domain(self):
        for msg in ('放下哑铃到再拿起，找左手碰头脸', Q+'，整个休息至少三秒且不超过五秒。'):
            a = self.call(msg)
            self.assertIsNone(a['candidate'])
            self.assertEqual(a['cost']['used'], 0)
        self.assertFalse(self.calls)

    def test_limits(self):
        for fee in (-1, True, self.run.limits['minimum']-1):
            with self.assertRaises(ValueError):
                self.call(max_views=fee)
        with self.assertRaises(ValueError):
            self.call(mode='pretend')
        self.assertFalse(self.calls)

    def test_duration_scope(self):
        s = Q+'，整个休息至少十秒。'
        a = self.call(s)
        self.assertEqual(a['reason'], 'duration_review')
        self.assertEqual(len(self.calls), 1)
        b = self.call(Q+'，整个休息至少九秒。')
        self.assertIsNotNone(b['candidate'])
        self.assertEqual(len(self.calls), 2)

    def test_mismatched_revision(self):
        self.call()
        self.data['source_id'] = '6'*64
        with self.assertRaises(ValueError):
            self.call()

    def test_single_hand_can_support_but_not_disprove(self):
        d = clock(3)
        for x in d['timeline']:
            del x['views']['1']
        events = points(d, '+-+')
        self.assertEqual(review.propose(d, events, mode='sign')['signed'], [4., 0., 4.])
        self.assertFalse(review.propose(d, events, mode='sign')['frames'])


if __name__ == '__main__':
    unittest.main()
