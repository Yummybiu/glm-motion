"""Private, local GLM observation store. One writer, many repeatable read-only lookups.

The database contains sensitive derived information; its digests detect mistakes,
not tampering. Never accept arbitrary third-party databases or use IDs to authorize access.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3

from request_journal import dumps, signature
from six_views import SITES, SIZE, Sheet, STRIDE, validate

SHAPE = (SITES, 96, 4096)
ROW_BYTES = math.prod(SHAPE[1:])*2
BYTES = SITES*ROW_BYTES
SCHEMA = 'glm-motion-6x96-bf16-v1'
PRECISION = 'bf16'


def _id(x):
    if type(x) is not str or len(x) != 64 or set(x)-set('0123456789abcdef'):
        raise ValueError('expected a digest')
    return x


def _check_reply(x):
    if (type(x) is not list or len(x) != 3 or type(x[2]) is not int or x[2] < 0 or
            any(type(a) not in (int, float) or not math.isfinite(a) for a in x[:2]) or
            not math.isfinite(x[1] - x[0])):
        raise ValueError('expected two finite logits and a token ID')
    return x


def _token_digest(revision, key, block):
    return sha256((SCHEMA+revision+key).encode('ascii')+block).hexdigest()


def _valid_clock(info, key):
    """Reuse all sheet invariants except for re-reading the original RGB."""
    if not isinstance(info, dict) or signature(info) != key:
        raise ValueError('wrong timeline')
    if not isinstance(info.get('rows'), list) or len(info['rows']) != SITES:
        raise ValueError('wrong timeline length')
    blank = sha256(bytes(STRIDE)).hexdigest()
    for r in info['rows']:
        if not isinstance(r, dict):
            raise ValueError('invalid frame descriptor')
        _id(r.get('rgb'))
    validate({**info, 'rows': [{**r, 'rgb': blank} for r in info['rows']]}, bytes(STRIDE*SITES))


class Clip:
    """A timestamped entry with no RGB. Reuse the sheet time base throughout."""

    def __init__(self, key, info):
        _valid_clock(info, _id(key))
        self.key, self.info = key, info
        self.source = info['source']

    def position(self, index):
        return Sheet.position(self, index)


class Store:
    """Tensor rows are never substituted across archives, sites or pinned producers."""

    def __init__(self, path, revision=None, *, readonly=False):
        self.path = Path(path).resolve()
        self.readonly = readonly
        if type(readonly) is not bool:
            raise ValueError('readonly must be a boolean')
        if not readonly:
            _id(revision)
        mode = 'ro' if readonly else 'rwc'
        self.db = sqlite3.connect(self.path.as_uri()+'?mode='+mode, uri=True, timeout=10)
        try:
            self._init(revision)
        except BaseException:
            self.close()
            raise

    def _init(self, revision):
        if not self.readonly:
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            names = {row[0] for row in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if names and names != {'binding', 'clips', 'receipts'}:
                raise ValueError('use a dedicated store')
            if not names:
                with self._transaction() as db:
                    db.execute('CREATE TABLE binding (kind TEXT PRIMARY KEY, producer TEXT NOT NULL)')
                    db.execute('CREATE TABLE clips (sheet TEXT PRIMARY KEY, source TEXT UNIQUE NOT NULL, '
                               'clock TEXT NOT NULL, data BLOB NOT NULL, checksum TEXT NOT NULL)')
                    db.execute('CREATE TABLE receipts (key TEXT PRIMARY KEY, payload TEXT NOT NULL, '
                               'checksum TEXT NOT NULL)')
                    db.execute('INSERT INTO binding VALUES (?,?)', (SCHEMA, revision))
        row = self.db.execute('SELECT kind,producer FROM binding').fetchall()
        if (len(row) != 1 or row[0][0] != SCHEMA or
                (revision is not None and row[0][1] != revision)):
            raise ValueError('wrong archive schema or model revision')
        self.revision = _id(row[0][1])
        self.loads = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.db.close()

    @contextmanager
    def _transaction(self):
        if self.readonly:
            raise ValueError('read-only archive')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield self.db
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def clips(self):
        out = {}
        for key, source, info, n in self.db.execute(
                'SELECT sheet,source,clock,length(data) FROM clips ORDER BY sheet'):
            item = Clip(key, json.loads(info))
            if item.source != source or dumps(item.info) != info or n != BYTES:
                raise ValueError('invalid clip metadata')
            out[key] = item
        return out

    def block(self, sheet):
        row = self.db.execute('SELECT data,checksum FROM clips WHERE sheet=?', (_id(sheet),)).fetchone()
        if row is None:
            raise KeyError('unknown sheet')
        blob, seal = row
        if type(blob) is not bytes or len(blob) != BYTES or seal != _token_digest(self.revision, sheet, blob):
            raise ValueError('broken visual feature block')
        self.loads += 1
        return blob

    def register(self, item, block):
        if not isinstance(item, Sheet) or validate(item.info, item.rgb) != item.key:
            raise ValueError('expected a complete observation sheet')
        if type(block) is not bytes or len(block) != BYTES:
            raise ValueError('wrong visual feature layout')
        seal = _token_digest(self.revision, item.key, block)
        source, raw = item.info['source'], dumps(item.info)
        with self._transaction() as db:
            old = db.execute('SELECT sheet,clock,checksum FROM clips WHERE source=?', (source,)).fetchone()
            if old is None:
                db.execute('INSERT INTO clips VALUES (?,?,?,?,?)', (item.key, source, raw, block, seal))
                return True
            if old != (item.key, raw, seal) or self.block(item.key) != block:
                raise ValueError('one recording with different metadata or vectors')
            return False

    def fetch(self, key):
        row = self.db.execute('SELECT payload,checksum FROM receipts WHERE key=?', (_id(key),)).fetchone()
        if row is None:
            return None
        raw, seal = row
        if signature([key, raw]) != seal:
            raise ValueError('corrupt score')
        return _check_reply(json.loads(raw))

    def put(self, rows):
        """Commit one validated decoder batch, without holding a lock during inference."""
        checked = [(_id(key), dumps(_check_reply(val))) for key, val in rows]
        if not checked or len({k for k, _ in checked}) != len(checked):
            raise ValueError('expected distinct rows')
        with self._transaction() as db:
            for key, val in checked:
                old = self.fetch(key)
                if old is not None:
                    if dumps(old) != val:
                        raise ValueError('changed score for an immutable input')
                else:
                    db.execute('INSERT INTO receipts VALUES (?,?,?)', (key, val, signature([key, val])))
