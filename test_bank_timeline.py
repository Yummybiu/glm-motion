"""Only synthetic samples. Model and video access are not required."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bank_timeline as w
from bank_query import SCHEMA, _commit
from request_journal import signature
from test_bank_query import Fake, YES, NO
from visual_bank import VisualBank, Block


def clock(n, size=4):
    return dict(schema=SCHEMA, source_id='a'*64, producer=Fake.producer, clock=100, batch=size, codec='bf16',
                timeline=[dict(frame=7+i*30, tick=100*i, pts=410+10*i,
                               views={'0': '%064x' % (2*i), '1': '%064x' % (2*i+1)}) for i in range(n)])


def answer(data, chars):
    events = []
    for row, v in zip(data['timeline'], chars):
        if v == '.':
            continue
        events.append(dict(frame=row['frame'], tick=row['tick'], pts=row['pts'],
                           state={'+': 'yes', '-': 'no', '?': 'unknown'}[v],
                           margin=2.0 if v == '+' else None))
    return events


class Reduction(unittest.TestCase):
    def test_exhaustive_no_crossing(self):
        # Independent brute-force specification: bracket any complete, nonempty run.
        for n in range(2, 7):
            data = clock(n)
            for text in product('+-?', repeat=n):
                wanted = []
                for a in range(n):
                    for d in range(a+2, n):
                        if text[a] != '+' or text[d] != '+' or '+' in text[a+1:d]:
                            continue
                        u = ''.join(text[a+1:d]).strip('?')
                        if u and set(u) == {'-'}:
                            wanted.extend(i for i in range(a+1, d) if text[i] == '-')
                plan = w.intervals(data, answer(data, text), max_gap=9)
                self.assertEqual(plan['frames'], [7+30*i for i in wanted])

    def test_unknown_edges(self):
        data = clock(7)
        r = w.finish(data, answer(data, '+?---?+'), answer(data, '..-+-..'))
        hit = r['candidate']
        self.assertEqual(hit['span_ticks'], [200, 600])
        self.assertEqual(hit['uncertain_edges'], [37, 157])
        self.assertEqual(hit['witness'], dict(frame=97, tick=300, pts=440))
        self.assertEqual(hit['distinct_frames'], 5)

    def test_absent_middle_and_short_break(self):
        data = clock(6)
        outer = answer(data, '+-?-++')
        plan = w.intervals(data, outer)
        self.assertEqual(plan['blocked'][0]['reason'], 'unknown_inside')
        self.assertEqual(w.finish(data, outer, [])['reason'], 'no_bounded_break')
        outer = answer(data, '+-+-++')
        r = w.finish(data, outer, answer(data, '.-.+..'))
        self.assertEqual(r['candidate']['distinct_frames'], 3)
        self.assertEqual([r['candidate'][k]['frame'] for k in ('before', 'witness', 'after')], [67, 97, 127])
        r = w.finish(data, outer, answer(data, '.+.+..'))
        self.assertEqual(r['reason'], 'tied_witnesses')
        self.assertEqual(r['tied_frames'], [37, 97])
        r = w.finish(data, outer, answer(data, '.?.-..'))
        self.assertEqual(r['reason'], 'no_confirmed_witness')
        self.assertEqual(r['unknown_witnesses'], [37])

    def test_time_brackets(self):
        d = clock(4)
        q = answer(d, '+?-+')
        self.assertEqual(w.intervals(d, q, max_gap='199/100')['blocked'][0]['reason'], 'wide_transition')
        self.assertEqual(w.intervals(d, q, max_gap='2')['frames'], [67])
        d['timeline'][-1].update(tick=8010, pts=1211)
        self.assertEqual(w.intervals(d, answer(d, '++-+'))['blocked'][0]['reason'], 'clock_gap')
        for value in [None, True, .1, 0, '-1', '1/0', 'inf', '']:
            with self.assertRaises(ValueError):
                w.intervals(d, answer(d, '++-+'), max_gap=value)

    def test_reject_unpaid_or_wrong_evidence(self):
        data = clock(4)
        q = answer(data, '+--+')
        for bad in [answer(data, '.+..'), answer(data, '+-..'), answer(data, '.++.')[::-1]]:
            with self.assertRaises(ValueError):
                w.finish(data, q, bad)
        for k, v in [('frame', 5), ('pts', 2), ('tick', 101), ('state', 'OK'),
                     ('margin', float('nan')), ('margin', -1), ('margin', True)]:
            r = answer(data, '.+-.')
            r[0][k] = v
            with self.assertRaises(ValueError):
                w.finish(data, q, r)

    def test_onsets(self):
        d = clock(7)
        self.assertEqual(w.intervals(d, answer(d, '--+?+--'))['frames'], [])
        self.assertEqual(w.intervals(d, answer(d, '--+?+--'))['blocked'][0]['reason'], 'no_confirmed_break')


class Run(unittest.TestCase):
    def setUp(self):
        self.data = clock(9)
        self.seen = []
        self.outer = 'holding?'
        self.inner = 'face?'

    def run_case(self, pair, amount, **kw):
        def decoder(data, reader, bank, question, frames, *, max_views):
            self.seen.append((question, frames))
            cost = w.s.quote(data, frames)
            self.assertEqual(cost['model_rows'], max_views)
            return dict(events=answer(data, pair[int(question == self.inner)]),
                        question=question, total_prefills=2*max_views, budget=cost, request='x',
                        index=signature(data), visual_encoder_calls=0)
        return w.ask(self.data, Fake(), None, self.outer, self.inner, max_views=amount, _ask=decoder, **kw)

    def test_two_stage_meter(self):
        text = ('++?--++++', '...+-....')
        estimate = w.bounds(self.data)
        self.assertEqual(estimate['minimum'], 18)
        with self.assertRaises(ValueError):
            self.run_case(text, 17)
        self.assertFalse(self.seen)
        r = self.run_case(text, 21)
        self.assertEqual(r['reason'], 'insufficient_budget')
        self.assertEqual(len(self.seen), 1)
        self.assertEqual(r['budget']['needed'], 22)
        self.assertEqual(r['budget']['model_rows'], 18)
        r = self.run_case(text, 22)
        self.assertEqual(r['decision'], 'candidate')
        self.assertEqual(r['budget']['query_prefills'], 44)
        self.assertEqual(self.seen[-1], (self.inner, [97, 127]))
        self.assertEqual(len(r['request']), 64)
        self.assertNotEqual(self.run_case(text, 22, max_gap='3')['request'], r['request'])

    def test_empty_candidates(self):
        r = self.run_case(('---------', ''), 18)
        self.assertEqual(r['reason'], 'no_bounded_break')
        self.assertIsNone(r['inner'])
        self.assertEqual(len(self.seen), 1)

    def test_preflight(self):
        for arg in ('  ', 'holding?', 'x'*257, '<|bad'):
            self.inner = arg
            with self.assertRaises(ValueError):
                self.run_case(('---------', ''), 18)
        self.assertFalse(self.seen)
        self.inner = 'face?'
        with self.assertRaises(ValueError):
            self.run_case(('---------', ''), 18, max_gap='0')
        self.data['producer'] = 'b'*64
        with self.assertRaises(ValueError):
            self.run_case(('---------', ''), 18)
        self.assertFalse(self.seen)

    def test_replay_and_padded_cost(self):
        with TemporaryDirectory() as path:
            bank = VisualBank(Path(path)/'test.db')
            for layout in w.b._manifest(self.data):
                bank.put(Block(layout, 'bf16', bytes(len(layout.pixels)*layout.tokens*8192)))

            def decode(reader, block, template, _):
                mode, flip = template
                flags = [int(k, 16)//2 in ([0, 4, 5, 6, 7, 8] if mode == self.outer else [3])
                         for k in block.layout.pixels]
                return [(YES if yes else NO)[int(flip)] for yes in flags]

            def sparse(*a, **kw):
                return w.s.ask(*a, **kw, _read=decode, _tensor=lambda block: block.layout.pixels,
                               _pack=lambda _, vals: vals)
            r = Fake()
            r.prepare = lambda q, flag, *args: (q, flag)
            z = w.ask(self.data, r, bank, self.outer, self.inner, max_views=26, _ask=sparse)
            self.assertEqual(z['candidate']['witness']['frame'], 97)
            self.assertEqual(z['budget']['query_prefills'], 52)
            self.assertEqual(z['budget']['inner_quote']['padding'], 2)
            self.assertEqual(len(z['inner']['events']), 3)

    def test_early_fail_before_model(self):
        with TemporaryDirectory() as d:
            idx = Path(d)/'map.json'
            _commit(idx, self.data)
            with patch.object(w.b, 'local_reader', side_effect=AssertionError), redirect_stderr(StringIO()):
                with redirect_stdout(StringIO()) as capture:
                    w.main(['--index', str(idx), '--quote'])
                self.assertEqual(json.loads(capture.getvalue())['ceiling'], 36)
                with self.assertRaises(SystemExit):
                    w.main(['--index', str(idx), '--max-views', '2', '--bank', 'x',
                            '--model', 'x', '--outer', 'x', '--inner', 'y'])


if __name__ == '__main__':
    unittest.main()
