"""Storage tests have no torch or GPU dependency."""
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import bank_query as b
import bank_shortlist as s
import row_bank as rows
from test_bank_query import Fake, YES, NO, fake_read
from visual_bank import Block, Layout, VisualBank


def key(i):
    return '%064x' % i


def source(a, codec):
    n = len(a.pixels)
    if codec == 'bf16':
        values = b''.join(bytes([j])*a.tokens*8192 for j in range(n))
    else:
        scales = b''.join(bytes([j])*a.tokens*4 for j in range(n))
        units = b''.join(bytes([j+16])*a.tokens*4096 for j in range(n))
        values = scales+units
    return Block(a, codec, values)


class Bank(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.out = self.path/'rows.db'
        self.bank = rows.RowBank(self.out)
        self.addCleanup(self.bank.close)
        self.layout = Layout(Fake.producer, 112, (key(0), key(1), key(2), key(3)))
        self.block = source(self.layout, 'bf16')
        self.bank.put(self.block)

    def test_roundtrip(self):
        for c in ('bf16', 'int8'):
            for side in (112, 224):
                a = Layout(key(42), side, (key(2), key(3), key(2)))
                block = source(a, c)
                self.assertTrue(self.bank.put(block))
                self.assertFalse(self.bank.put(block))
                p, q = self.bank.get(a, c, [2, 0])
                self.assertEqual(p.layout.pixels, q.layout.pixels)
                if c == 'int8':
                    self.assertEqual(p.data, bytes([2])*4*a.tokens+bytes([18])*4096*a.tokens)
                    self.assertEqual(q.data, bytes(4*a.tokens)+bytes([16])*4096*a.tokens)
                else:
                    self.assertEqual(p.data, bytes([2])*8192*a.tokens)
                    self.assertEqual(q.data, bytes(8192*a.tokens))

    def test_other_shape(self):
        with self.assertRaises(KeyError):
            self.bank.get(Layout(Fake.producer, 112, (key(0),)), 'bf16', [0])

    def test_offsets(self):
        for ids in ([], [0, 0], [4], [-1], [False], [1.0]):
            with self.assertRaises(ValueError):
                self.bank.get(self.layout, 'bf16', ids)

    def test_readonly(self):
        with rows.RowBank(self.out, read_only=True) as ro:
            with self.assertRaises(PermissionError):
                ro.put(self.block)
            self.assertEqual(ro.get(self.layout, 'bf16', [0])[0].data, bytes(16*8192))

    def test_robust_payload(self):
        with closing(sqlite3.connect(self.out)) as db, db:
            db.execute('UPDATE row_payload SET value=zeroblob(length(value)) WHERE pos=2')
        self.assertEqual(self.bank.get(self.layout, 'bf16', [0])[0].data, bytes(16*8192))
        with self.assertRaises(ValueError):
            self.bank.get(self.layout, 'bf16', [2])
        with self.assertRaises(ValueError):
            self.bank.put(self.block)

    def test_missing(self):
        with closing(sqlite3.connect(self.out)) as db, db:
            db.execute('DELETE FROM row_payload WHERE pos=1')
        with self.assertRaises(ValueError):
            self.bank.get(self.layout, 'bf16', (0, 1, 2))

    def test_change_pixels(self):
        with closing(sqlite3.connect(self.out)) as db, db:
            db.execute('UPDATE row_source SET original=?', ('wrong',))
        with self.assertRaises(ValueError):
            self.bank.get(self.layout, 'bf16', (0,))

    def test_atomic_failure(self):
        new = source(Layout(key(82), 112, (key(7), key(6))), 'bf16')
        with closing(sqlite3.connect(self.out)) as db, db:
            db.execute("CREATE TRIGGER interrupt BEFORE INSERT ON row_payload WHEN NEW.pos=1 "
                       "BEGIN SELECT RAISE(ABORT,'injected'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.bank.put(new)
        with self.assertRaises(KeyError):
            self.bank.get(new.layout, 'bf16', [0])
        with closing(sqlite3.connect(self.out)) as db, db:
            db.execute('DROP TRIGGER interrupt')
        self.assertTrue(self.bank.put(new))

    def test_never_replaces(self):
        modified = Block(self.layout, 'bf16', bytes(len(self.block.data)))
        with self.assertRaises(ValueError):
            self.bank.put(modified)
        self.assertFalse(self.bank.put(self.block))

    def test_convert_and_read(self):
        source_db = self.path/'full.db'
        bank = VisualBank(source_db)
        other = Layout(Fake.producer, 112, (key(4), key(5)))
        layouts = [self.layout, other]
        bank.put(self.block)
        with self.assertRaises(KeyError):
            rows.convert(bank, layouts, 'bf16', self.bank)
        bank.put(source(other, 'bf16'))
        self.assertEqual(rows.convert(bank, layouts, 'bf16', self.bank)['copied'], 2)
        dm = dict(schema=b.SCHEMA, source_id=key(24), producer=Fake.producer, batch=4, clock=3,
                  codec='bf16', timeline=[dict(frame=i, pts=2*i, tick=i*2,
                  views={'0': key(i*2), '1': key(i*2+1)}) for i in range(3)])
        table = {key(i): YES if i == 3 else NO for i in range(6)}
        reader = Fake(table)
        got = []
        for inp in (bank, self.bank):
            got.append(s.ask(dm, reader, inp, 'touch?', [1], max_views=4,
                             _pack=lambda reader, x: x, _tensor=lambda z: z.layout.pixels, _read=fake_read))
        full, small = got
        self.assertEqual(full['events'], small['events'])
        self.assertEqual(full['request'], small['request'])
        self.assertEqual(full['total_prefills'], 8)
        self.assertEqual(full['budget']['rows_read'], 4)
        self.assertEqual(small['budget']['rows_read'], 2)
        self.assertEqual(small['budget']['payload_bytes'], 2*16*8192)
        index = self.path/'a.json'
        b._commit(index, dm)
        with redirect_stdout(io.StringIO()) as cap:
            rows.main(['--bank', str(source_db), '--index', str(index), '--rows', str(self.out)])
        self.assertEqual(json.loads(cap.getvalue())['copied'], 0)

    def test_different_files(self):
        with self.assertRaises(ValueError):
            rows.convert(VisualBank(self.out, read_only=True), [], 'bf16', self.bank)

    def test_frame_offsets_interleaved(self):
        a = Layout(Fake.producer, 112, (key(3), key(4)))
        self.bank.put(source(a, 'bf16'))
        layouts = [self.layout, a, self.layout]
        chunks = list(rows.stream_rows(layouts, [0, 2, 4, 6, 7], self.bank, 'bf16',
                                        lambda part: part.data[0]))
        self.assertEqual([c[0].selected for c in chunks], [(4,), (0, 2, 6, 7)])
        self.assertEqual(chunks[1][-1], (0, 2, 0, 1))


if __name__ == '__main__':
    unittest.main()
