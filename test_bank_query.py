"""No video, network or GPU required. Numerical GLM equivalence is a separate smoke check."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import bank_query as b
from episode_video import Archive, write_archive
from visual_bank import Block, Layout, VisualBank


YES = ((3., -1., 32), (-1., 3., 33))
NO = YES[::-1]


def fake_load(block, _):
    return block


def fake_read(reader, block, pair, originals):
    return [reader.table[k][pair[0]] for k in block.layout.pixels]


class Fake:
    producer = '5'*64

    def __init__(self, table=None, fail=False):
        self.table = table
        self.prepared = []
        self.runs = 0
        self.fail = fail

    def prepare(self, question, flipped, side, n):
        item = (int(flipped), n)
        self.prepared.append(item)
        return item

    def publish(self, bank, images, side, codecs):
        self.runs += 1
        if self.fail and self.runs == 2:
            raise ConnectionError('interrupt after first block')
        keys = tuple(hashlib.sha256(x.tobytes()).hexdigest() for x in images)
        layout = Layout(self.producer, side, keys)
        width = 8192 if codecs[0] == 'bf16' else 4100
        bank.put(Block(layout, codecs[0], bytes(len(images)*layout.tokens*width)))
        return layout, None


class Chronology(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.file = self.folder/'source.sqlite'
        self.index = self.folder/'map.json'
        self.bank = VisualBank(self.folder/'vectors.sqlite')
        # Top and bottom clocks have different PTS units, and the third frame is repeated.
        def rows():
            for i, indices in enumerate([(1, 2), (3,), (1, 2), (4, 5), ()]):
                items = {}
                for side, num in enumerate(indices):
                    img = bytes([num])*112*112*3
                    items[side] = (dict(box=[1, 2, 41, 42], rgb=hashlib.sha256(img).hexdigest()), img)
                yield 10*i, 7*i-29, 14*i, items
        info = dict(source='private/demo', width=56, height=56, clock=21, pose=dict(pts_step=2))
        write_archive(self.file, info, rows())
        self.source = Archive(self.file)
        self.data = b.timeline(self.source, Fake.producer, batch=2)
        self.keys = [k for z in b._manifest(self.data) for k in z.pixels]
        self.scores = dict.fromkeys(self.keys, NO)
        self.scores[self.keys[3]] = YES

    def run_query(self, reader, data=None, **kwargs):
        return b.query_index(self.data if data is None else data, reader, self.bank, '手抓着东西吗？',
                             _load=fake_load, _read=fake_read, **kwargs)

    def test_portable_quote(self):
        self.assertEqual(b.quote(self.data), dict(positions=5, unique_views=5, batches=3,
                visual_tokens=80, query_prefills=10, payload_bytes=655360))
        self.assertNotIn('private/demo', str(self.data))

    def test_exact_times(self):
        out = b.analyze(self.data, self.scores)
        self.assertEqual(out['best']['frame'], 30)
        self.assertEqual(out['best']['pts'], -8)
        self.assertEqual(out['best']['seconds'], 2)
        self.assertEqual(out['states'], dict(yes=1, no=2, unknown=2))
        self.assertEqual(out['best']['hands']['0']['orders'], [4., 4.])

    def test_ties_between_times(self):
        self.scores[self.keys[0]] = YES
        out = b.analyze(self.data, self.scores)
        self.assertEqual((out['best'], out['reason'], out['tied_frames']), (None, 'tied', [0, 20, 30]))

    def test_no_valid_hand(self):
        for vote in [(YES[0], NO[1]), ((3, 2, 0), YES[1]), ((0, 0, 32), YES[1])]:
            self.scores[self.keys[3]] = vote
            answer = b.analyze(self.data, self.scores)
            self.assertIsNone(answer['best'])
            self.assertEqual(answer['reason'], 'no_agreement')
            self.assertEqual(answer['events'][3]['state'], 'unknown')

    def test_no_missing_or_invented_key(self):
        for delta in (True, False):
            scores = self.scores.copy()
            if delta:
                del scores[self.keys[0]]
            else:
                scores['extra'] = YES
            with self.assertRaises(ValueError):
                b.analyze(self.data, scores)

    def test_invalid_logits(self):
        for vote in [(1, 0, 33), (0, 1, 32), (0, 1, -1), (0, float('inf'), 32), (1, float('nan'), 33)]:
            self.scores[self.keys[0]] = (vote, YES[1])
            with self.assertRaises(ValueError):
                b.analyze(self.data, self.scores)

    def test_invalid_calendar(self):
        for key, value in [('clock', False), ('batch', 17), ('producer', 'x'), ('codec', 'float32')]:
            data = dict(self.data)
            data[key] = value
            with self.assertRaises(ValueError):
                b._manifest(data)
        for key, value in [('tick', 27), ('frame', 1), ('pts', 100), ('views', {'2': self.keys[0]})]:
            data = deepcopy(self.data)
            data['timeline'][2][key] = value
            with self.assertRaises(ValueError):
                b._manifest(data)
        data = deepcopy(self.data)
        for item in data['timeline']:
            item['views'].clear()
        with self.assertRaises(ValueError):
            b._manifest(data)

    def test_publication(self):
        b._commit(self.index, self.data)
        b._commit(self.index, self.data)
        with self.assertRaises(ValueError):
            b._commit(self.index, dict(self.data, batch=1))
        self.assertEqual(b.load_index(self.index), self.data)
        encoded = json.loads(self.index.read_bytes())
        encoded['data']['clock'] *= 2
        self.index.write_text(json.dumps(encoded), encoding='utf8')
        with self.assertRaises(ValueError):
            b.load_index(self.index)

    def test_budget_stops_before_model(self):
        with self.assertRaises(ValueError):
            self.run_query(Fake(), max_views=4)
        b._commit(self.index, self.data)
        base = ['ask', '--bank', str(self.bank.path), '--model', 'unused', '--index', str(self.index),
                '--question', 'a', '--max-views', '9']
        for extra in [['--question', 'b'], ['--verify-archive', str(self.file)], ['--question', '<|assistant|>']]:
            with redirect_stderr(io.StringIO()), patch.object(b, 'local_reader') as reader, self.assertRaises(SystemExit):
                b.main(base + extra)
            reader.assert_not_called()

    def test_missing_bank(self):
        with self.assertRaises(KeyError):
            self.run_query(Fake())
        with self.assertRaises(ValueError):
            self.run_query(Fake(), dict(self.data, producer='8'*64))
        with self.assertRaises(ValueError):
            self.run_query(Fake(), dict(self.data, codec='int8'), verify=self.source)

    def test_info_cpu(self):
        b._commit(self.index, self.data)
        with redirect_stdout(io.StringIO()) as out:
            b.main(['info', '--index', str(self.index)])
        self.assertEqual(json.loads(out.getvalue())['payload_bytes'], 655360)

    def test_interrupt_resume_without_source_pixels(self):
        try:
            import PIL
        except ImportError:
            self.skipTest('Pillow not installed')
        with self.assertRaises(ConnectionError):
            b.build_index(self.source, Fake(fail=True), self.bank, self.index, batch=2)
        self.assertFalse(self.index.exists())
        self.assertEqual(self.bank.stats()['bf16']['batches'], 1)
        a = b.build_index(self.source, Fake(), self.bank, self.index, batch=2)
        self.assertEqual(a['encoded'], 3)
        r = Fake(self.scores)
        z = b.build_index(self.source, r, self.bank, self.index, batch=2)
        self.assertEqual((z['encoded'], r.runs), (0, 0))
        with self.assertRaises(ValueError):
            b.build_index(self.source, r, self.bank, self.index, codec='int8', batch=2)
        self.file.unlink()
        x = self.run_query(r)
        self.assertEqual(x['best']['frame'], 30)
        self.assertEqual(r.prepared, [(0, 2), (1, 2), (0, 1), (1, 1)])
        self.assertEqual(x['visual_encoder_calls'], 0)
        self.assertEqual(x['total_prefills'], 10)
        with sqlite3.connect(self.bank.path) as db:
            db.execute('DELETE FROM token_block')
        db.close()
        with self.assertRaises(KeyError):
            self.run_query(r)

    def test_question_change_no_rebuild(self):
        for layout in b._manifest(self.data):
            self.bank.put(Block(layout, 'bf16', bytes(len(layout.pixels)*16*8192)))
        def ask(q):
            return b.query_index(self.data, Fake(self.scores), self.bank, q, _load=fake_load, _read=fake_read)
        self.assertNotEqual(ask('a')['request'], ask('b')['request'])
        for q in ['   ', 'a'*257, '<|escape|>']:
            with self.assertRaises(ValueError):
                ask(q)

    def test_partial_logit_batch_aborts(self):
        for l in b._manifest(self.data):
            self.bank.put(Block(l, 'bf16', bytes(len(l.pixels)*16*8192)))
        with self.assertRaises(ValueError):
            b.query_index(self.data, Fake(self.scores), self.bank, 'a', _load=fake_load, _read=lambda *a: [])


if __name__ == '__main__':
    unittest.main()
