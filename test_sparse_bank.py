"""CPU-only checks for the shortlist command, accounting, and row continuity."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bank_query as b
import bank_shortlist as s
import sparse_bank as sp
from test_bank_query import Fake, YES, NO, fake_read
from visual_bank import Layout, Block, VisualBank


def key(i):
    return '%064x' % i


def layout(*rows, rev=6, size=112):
    return Layout(key(rev), size, tuple(key(x) for x in rows))


class Plans(unittest.TestCase):
    def test_exhaustive(self):
        for shape in [(2, 1, 2), (1, 3, 2, 2), (3, 3, 1), (4, 3)]:
            n = sum(shape)
            blocks = []
            sizes = {}
            start = 0
            for width in shape:
                indices = tuple(range(start, start+width))
                sizes.update(dict.fromkeys(indices, width))
                blocks.append(layout(*indices))
                start += width
            for bits in product((0, 1), repeat=n):
                want = [i for i, v in enumerate(bits) if v]
                visited = []

                def fetch(j, x):
                    visited.append(j)
                    return x, [int(y, 16) for y in x.pixels]

                seen = []
                paid = 0
                for g, x, rows in sp.stream(blocks, reversed(want), fetch):
                    self.assertEqual(g.indices, rows)
                    self.assertEqual(x.pixels, tuple(map(key, rows)))
                    self.assertEqual({sizes[j] for j in rows}, {len(rows)})
                    seen.extend(g.selected)
                    paid += len(rows)
                counts = sp.cost(blocks, want)
                self.assertEqual(sorted(seen), want)
                self.assertEqual(visited, sorted(set(visited)))
                self.assertEqual(len(visited), counts['source_blocks'])
                self.assertEqual(paid, counts['model_rows'])
                expected = sum(((sum(sizes[j] == m for j in want)+m-1)//m)*m for m in set(shape))
                self.assertEqual(paid, expected)
                self.assertEqual(counts['padding'], paid-len(want))

    def test_repeated_content_distinct_ids(self):
        a = layout(1, 1, 1, 1)
        [(group, _, rows)] = sp.stream([a], [1, 3], lambda i, x: (a, [0, 1, 2, 3]))
        self.assertEqual(rows, (1, 3, 3, 3))
        self.assertEqual(group.selected, (1, 3))

    def test_shape_1925(self):
        blocks = [layout(*range(i, min(i+8, 1925))) for i in range(0, 1925, 8)]
        ids = list(range(740)) + [1920, 1922]
        count = sp.cost(blocks, ids)
        self.assertEqual((count['requested'], count['model_rows'], count['batches']), (742, 749, 94))

    def test_wrong_source(self):
        block = layout(0, 1)
        for wrong in [(block, [1]), (layout(1, 0), [1, 0])]:
            with self.assertRaises(ValueError):
                list(sp.stream([block], [0], lambda *a: wrong))

    def test_empty(self):
        self.assertEqual(list(sp.stream([layout(0)], [], None)), [])

    def test_fail_before_read(self):
        for ids in ([1, 1], [False], [-1], [2], [0, 'x'], [0.0]):
            with self.assertRaises(ValueError):
                list(sp.stream([layout(0, 1)], ids, None))
        for extra in (None, layout(1, rev=2), layout(1, size=224)):
            with self.assertRaises(ValueError):
                sp.cost([layout(1), extra], [0])

    def test_bad_group(self):
        for ids, n in [((0, 1), 1), ((2, 1), 2), ((0, 0), 2), ((1, 2, 1), 2),
                       ((-1,), 1), ((0,), 2), ((1,), 0), ((), 1), ((1,), True)]:
            with self.assertRaises(ValueError):
                sp.Group(ids, n)


class Selected(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.map = self.path/'map.json'
        self.bank = VisualBank(self.path/'bank.sqlite')
        data = dict(schema=b.SCHEMA, batch=3, codec='bf16', clock=9, source_id=key(88),
                    producer=Fake.producer, timeline=[])
        for i, row in enumerate([(0, 1), (2, 3), (4,), (), (5, 6), (7,), (2, 3)]):
            data['timeline'].append(dict(frame=i*10, pts=-7+i, tick=i*3,
                                         views={str(j): key(v) for j, v in enumerate(row)}))
        self.data = data
        b._commit(self.map, data)
        self.reader = Fake({key(i): YES if i == 3 else NO for i in range(8)})
        self.layouts = b._manifest(data)
        for block in self.layouts:
            self.bank.put(Block(block, 'bf16', bytes(len(block.pixels)*16*8192)))

    def run_fake(self, ids, limit=8, text='holding?', read=fake_read):
        return s.ask(self.data, self.reader, self.bank, text, ids, max_views=limit,
                     _tensor=lambda z: z.layout.pixels,
                     _pack=lambda reader, x: x, _read=read)

    def test_scope(self):
        answer = self.run_fake([10])
        self.assertEqual(answer['scope'], 'selected_only')
        self.assertEqual(answer['best']['frame'], 10)
        self.assertEqual(answer['best']['pts'], -6)
        self.assertEqual(answer['budget']['unobserved'], 6)
        self.assertEqual(answer['budget']['padding'], 1)
        self.assertEqual(answer['budget']['rows_read'], 6)
        self.assertEqual(answer['total_prefills'], 6)
        self.assertEqual([q['frame'] for q in answer['events']], [10])
        both = self.run_fake([60, 10])
        self.assertEqual(both['reason'], 'tied')
        self.assertEqual(both['tied_frames'], [10, 60])
        self.assertEqual(both['total_prefills'], 6)
        self.assertNotEqual(both['request'], answer['request'])

    def test_fractional_pts(self):
        self.assertEqual(s.frames_between(self.data, [('1/3', '1'), ('0.5', '4/3')]), [10, 20, 30])
        for bad in [[('1/3', '1/3')], [(1/3, 1)], [(-1, 2)], [('1/0', 2)],
                    [('NaN', 1)], [(5, 8)], []]:
            with self.assertRaises(ValueError):
                s.frames_between(self.data, bad)

    def test_no_observed_hand(self):
        r = self.run_fake([30], 0)
        self.assertEqual(r['decision'], 'review')
        self.assertEqual(r['total_prefills'], 0)
        self.assertEqual(r['states'], {'unknown': 1})

    def test_budget_before_inference(self):
        with patch.object(self.bank, 'get', side_effect=AssertionError):
            for n in (2, False, None):
                with self.assertRaises(ValueError):
                    self.run_fake([10], n)
            with self.assertRaises(ValueError):
                self.run_fake([10], text='<|image|>')
        self.assertFalse(self.reader.prepared)

    def test_incompatible_reader(self):
        self.reader.producer = key(999)
        with self.assertRaises(ValueError):
            self.run_fake([10])

    def test_not_an_indexed_frame(self):
        for ids in ([1], [10, 10], [], [True], [0, 20.0]):
            with self.assertRaises(ValueError):
                s.quote(self.data, ids)
            with self.assertRaises(ValueError):
                b.analyze(self.data, {}, frames=ids)

    def test_missing_block(self):
        self.bank = VisualBank(self.path/'unrelated.sqlite')
        with self.assertRaises(KeyError):
            self.run_fake([10])

    def test_incorrect_codec(self):
        block = self.layouts[0]
        with patch.object(self.bank, 'get', return_value=Block(block, 'int8', bytes(3*16*4100))):
            with self.assertRaises(ValueError):
                self.run_fake([0])

    def test_partial_decoder(self):
        with self.assertRaises(ValueError):
            self.run_fake([20], read=lambda *a: [])

    def test_answer_follows_source_order(self):
        a = self.run_fake([50, 20, 40])
        self.assertEqual([z['frame'] for z in a['events']], [20, 40, 50])
        self.assertEqual(a['total_prefills'], 10)
        self.assertEqual(a['budget']['source_blocks'], 2)
        self.assertEqual(a['request'], self.run_fake([20, 40, 50])['request'])
        self.assertNotEqual(a['request'], self.run_fake([20, 40, 50], text='visible?')['request'])

    def test_full_coverage(self):
        ids = [r['frame'] for r in self.data['timeline']]
        r = self.run_fake(ids)
        self.assertEqual(r['events'], b.analyze(self.data, self.reader.table)['events'])
        self.assertEqual(r['total_prefills'], 16)

    def test_quote_cli_cpu(self):
        args = ['--index', str(self.map), '--seconds', '1/3', '2/3']
        with patch.object(b, 'local_reader', side_effect=AssertionError):
            stream = StringIO()
            with redirect_stdout(stream):
                s.main(args+['--quote'])
            self.assertEqual(json.loads(stream.getvalue())['frames'], [10])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                s.main(args+['--bank', 'foo', '--model', 'bar', '--question', 'q', '--max-views', '2'])


if __name__ == '__main__':
    unittest.main()
