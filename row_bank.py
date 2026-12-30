"""Optional row-addressable derivative of a private, fixed-layout token bank.

Original batch identity and row number are retained. The same pixel digest
from a different shape is not an interchangeable source. Each lookup returns
only requested row payloads and verifies their binding. A write transaction
commits a complete original block or none of it. Only open trusted databases.
"""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sqlite3

from request_journal import dumps
from visual_bank import Layout, Block


def _row(layout, j):
    if not isinstance(layout, Layout) or type(j) is not int or not 0 <= j < len(layout.pixels):
        raise ValueError('invalid source row')
    return Layout(layout.producer, layout.side, (layout.pixels[j],))


def split(block):
    """Split exactly, without converting or requantizing a single element."""
    if not isinstance(block, Block):
        raise ValueError('invalid block')
    layout = block.layout
    t = layout.tokens
    n = len(layout.pixels)
    for i in range(n):
        if block.codec == 'bf16':
            stride = t*8192
            raw = block.data[i*stride:(i+1)*stride]
        else:
            # A block contains all token scales first, then all signed bytes.
            head = n*t*4
            start = head+i*t*4096
            raw = block.data[i*t*4:(i+1)*t*4]+block.data[start:start+t*4096]
        yield Block(_row(layout, i), block.codec, raw)


def _stamp(parent, codec, offset, row):
    prefix = f'v1/{parent}/{codec}/{offset}/{row.layout.pixels[0]}/'.encode('ascii')
    h = sha256(prefix)
    h.update(row.data)
    return h.hexdigest()


def _validate(layout, codec):
    if not isinstance(layout, Layout) or codec not in ('bf16', 'int8'):
        raise ValueError('invalid layout or codec')
    return layout.identity


class RowBank:
    """One connection per thread. Close it explicitly or use a with block."""

    def __init__(self, path, *, read_only=False):
        self.path = Path(path).resolve()
        self.read_only = read_only
        self._db = sqlite3.connect(self.path.as_uri()+('?mode=ro' if read_only else '?mode=rwc'),
                                   uri=True, timeout=10)
        try:
            self._db.execute('PRAGMA trusted_schema=OFF')
            if not read_only:
                with self._db:
                    self._db.execute('CREATE TABLE IF NOT EXISTS row_source ('
                                     'parent TEXT NOT NULL, codec TEXT NOT NULL, original TEXT NOT NULL, '
                                     'checksum TEXT NOT NULL, PRIMARY KEY(parent,codec))')
                    self._db.execute('CREATE TABLE IF NOT EXISTS row_payload ('
                                     'parent TEXT NOT NULL, codec TEXT NOT NULL, pos INTEGER NOT NULL, '
                                     'checksum TEXT NOT NULL, value BLOB NOT NULL, '
                                     'PRIMARY KEY(parent,codec,pos))')
        except BaseException:
            self.close()
            raise

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, trace):
        self.close()

    def _source(self, layout, codec):
        k = _validate(layout, codec)
        row = self._db.execute('SELECT original,checksum FROM row_source WHERE parent=? AND codec=?',
                               (k, codec)).fetchone()
        if row is None:
            raise KeyError('missing source block in row bank')
        if row[0] != dumps(asdict(layout)):
            raise ValueError('unexpected parent layout')
        return k, row[1]

    def get(self, layout, codec, indices):
        """Read a subset of one source batch, in the requested order."""
        indices = tuple(indices)
        if (not indices or any(type(i) is not int for i in indices) or
                len(set(indices)) != len(indices)):
            raise ValueError('supply distinct row offsets')
        expected = {i: _row(layout, i) for i in indices}
        k, _ = self._source(layout, codec)
        placeholders = ','.join('?' for _ in indices)
        sql = ('SELECT pos,checksum,value FROM row_payload WHERE parent=? AND codec=? '
               'AND pos IN ('+placeholders+')')
        rows = {}
        with closing(self._db.execute(sql, (k, codec, *indices))) as cur:
            for j, checksum, raw in cur:
                obj = Block(expected[j], codec, raw)
                if j in rows or _stamp(k, codec, j, obj) != checksum:
                    raise ValueError('row content or position changed')
                rows[j] = obj
        if rows.keys() != expected.keys():
            raise ValueError('incomplete committed row block')
        return tuple(rows[j] for j in indices)

    def put(self, block):
        """Check for an existing identical value. Never update it in place."""
        if self.read_only:
            raise PermissionError('read-only row bank')
        if not isinstance(block, Block):
            raise ValueError('expected a token block')
        layout = block.layout
        k = _validate(layout, block.codec)
        with self._db as db:
            cur = db.execute('INSERT INTO row_source VALUES(?,?,?,?) '
                             'ON CONFLICT(parent,codec) DO NOTHING',
                             (k, block.codec, dumps(asdict(layout)), block.checksum))
            if cur.rowcount:
                items = ((k, block.codec, j, _stamp(k, block.codec, j, item), item.data)
                         for j, item in enumerate(split(block)))
                db.executemany('INSERT INTO row_payload VALUES(?,?,?,?,?)', items)
                return True
            if (self._source(layout, block.codec)[1] != block.checksum or
                    self.get(layout, block.codec, range(len(layout.pixels))) != tuple(split(block))):
                raise ValueError('existing source block or row content differs')
            return False


def convert(bank, layouts, codec, destination):
    """Import frozen source batches without reading RGB images or loading a model."""
    if bank.path == destination.path:
        raise ValueError('use a different file for the optional row bank')
    encoded = checked = total = 0
    for layout in layouts:
        src = bank.get(layout, codec)
        if src is None:
            raise KeyError('missing batch in original visual bank')
        new = destination.put(src)
        encoded += len(layout.pixels) * int(new)
        checked += len(layout.pixels)
        total += len(src.data)
    return dict(copied=encoded, verified=checked, payload_bytes=total)


def _one(block):
    from visual_bank import tensor
    return tensor(block)[0]


def stream_rows(layouts, requested, bank, codec, decode=_one):
    """Read each needed row once and supply the same batch shapes as sparse_bank.stream."""
    from sparse_bank import stream
    layouts = tuple(layouts)
    indices = tuple(requested)
    want = set(indices)
    starts = []
    offset = 0
    for item in layouts:
        starts.append(offset)
        offset += len(item.pixels)

    def load(j, layout):
        start = starts[j]
        n = len(layout.pixels)
        parts = [i for i in range(n) if start+i in want]
        rows = bank.get(layout, codec, parts)
        if len(rows) != len(parts):
            raise ValueError('incomplete row read')
        values = [None]*n
        for i, part in zip(parts, rows):
            if part.layout != _row(layout, i) or part.codec != codec:
                raise ValueError('row is not bound to the source')
            values[i] = decode(part)
        return layout, values

    yield from stream(layouts, indices, load)


def main(argv=None):
    import argparse
    from bank_query import load_index, _manifest
    from visual_bank import VisualBank
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True)
    parser.add_argument('--bank', required=True)
    parser.add_argument('--rows', required=True)
    args = parser.parse_args(argv)
    path = Path(args.rows).resolve()
    if path in (Path(args.bank).resolve(), Path(args.index).resolve()):
        parser.error('choose a separate row database')
    data = load_index(args.index)
    bank = VisualBank(args.bank, read_only=True)
    with RowBank(path) as out:
        print(dumps(convert(bank, _manifest(data), data['codec'], out)))


if __name__ == '__main__':
    main()
