"""Local storage for fixed-layout GLM image tokens.

Only ever use a private database. Embeddings can reveal the contents of a
recording. No pickle or model code is stored. Commit one complete batch.
The producer revision should identify model, processor, software and device.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

from request_journal import dumps, signature

SCHEMA = 'glm-image-bank-v1'


def _hash(value):
    return isinstance(value, str) and bool(re.fullmatch('[0-9a-f]{64}', value))


@dataclass(frozen=True)
class Layout:
    producer: str
    side: int
    pixels: tuple

    def __post_init__(self):
        if not _hash(self.producer):
            raise ValueError('expected a producer digest')
        if type(self.side) is not int or self.side not in (112, 224):
            raise ValueError('only fixed square 112 or 224 inputs')
        if (not isinstance(self.pixels, tuple) or not 1 <= len(self.pixels) <= 16 or
                not all(_hash(k) for k in self.pixels)):
            raise ValueError('supply ordered pixel digests for one batch')

    @property
    def tokens(self):
        return (self.side // 28) ** 2

    @property
    def shape(self):
        return (len(self.pixels), self.tokens, 4096)

    @property
    def identity(self):
        return signature(dict(schema=SCHEMA, layout=asdict(self)))


@dataclass(frozen=True)
class Block:
    layout: Layout
    codec: str
    data: bytes

    def __post_init__(self):
        if not isinstance(self.layout, Layout) or self.codec not in ('bf16', 'int8'):
            raise ValueError('unexpected image feature layout')
        n, t, d = self.layout.shape
        width = 2 * d if self.codec == 'bf16' else d + 4
        if type(self.data) is not bytes or len(self.data) != n * t * width:
            raise ValueError('unexpected image feature length')

    @property
    def checksum(self):
        return sha256((self.layout.identity + self.codec).encode('ascii') + self.data).hexdigest()


def store_bytes(layout, features, codec='bf16'):
    """Portable little-endian bfloat16 or signed symmetric int8 with one scale per token."""
    import numpy as np
    import torch
    if (not isinstance(layout, Layout) or tuple(features.shape) != layout.shape or
            features.dtype != torch.bfloat16):
        raise ValueError('unexpected tensor shape or dtype')
    a = features.detach().contiguous().cpu()
    if not torch.isfinite(a).all().item():
        raise ValueError('non-finite model output')
    if codec == 'bf16':
        data = a.view(torch.uint16).numpy().astype('<u2', copy=False).tobytes()
    elif codec == 'int8':
        x = a.float().numpy()
        scale = np.max(np.abs(x), axis=-1, keepdims=True) / 127
        scale[scale == 0] = 1
        units = np.rint(x / scale).clip(-127, 127).astype(np.int8)
        data = scale.astype('<f4', copy=False).tobytes() + units.tobytes()
    else:
        raise ValueError('unknown codec')
    return Block(layout, codec, data)


def tensor(block, device='cpu'):
    """Return fresh memory. No shared, mutable buffers from the database."""
    import numpy as np
    import torch
    if not isinstance(block, Block):
        raise ValueError('expected Block')
    n, t, d = block.layout.shape
    if block.codec == 'bf16':
        bits = np.frombuffer(block.data, '<u2').astype(np.uint16, copy=True)
        out = torch.from_numpy(bits).view(torch.bfloat16).reshape((n, t, d))
    else:
        scale = np.frombuffer(block.data, '<f4', count=n*t).reshape(n, t, 1)
        q = np.frombuffer(block.data, np.int8, offset=4*n*t).reshape(n, t, d)
        if np.any(q == -128) or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError('invalid int8 block')
        out = torch.from_numpy(scale * q).to(torch.bfloat16)
    if not torch.isfinite(out).all().item():
        raise ValueError('non-finite cached tokens')
    return out.to(device)


class VisualBank:
    """Read-through primitive. A writer may retry, but cannot silently replace a value."""
    def __init__(self, path, *, read_only=False):
        self.path = Path(path).resolve()
        self.read_only = read_only
        if not read_only:
            with closing(self._db()) as db, db:
                db.execute('CREATE TABLE IF NOT EXISTS token_block ('
                           'key TEXT NOT NULL, codec TEXT NOT NULL, layout TEXT NOT NULL, '
                           'checksum TEXT NOT NULL, value BLOB NOT NULL, PRIMARY KEY(key,codec))')

    def _db(self):
        uri = self.path.as_uri() + ('?mode=ro' if self.read_only else '?mode=rwc')
        db = sqlite3.connect(uri, uri=True, timeout=10)
        db.execute('PRAGMA trusted_schema=OFF')
        return db

    @staticmethod
    def _layout(layout, codec):
        if not isinstance(layout, Layout) or codec not in ('bf16', 'int8'):
            raise ValueError('invalid lookup')
        return layout.identity, codec

    def _get(self, db, layout, codec):
        row = db.execute('SELECT layout,checksum,value FROM token_block WHERE key=? AND codec=?',
                         self._layout(layout, codec)).fetchone()
        if row is None:
            return None
        meta, checksum, data = row
        obj = Block(layout, codec, data)
        if dumps(asdict(layout)) != meta or obj.checksum != checksum:
            raise ValueError('token block or provenance mismatch')
        return obj

    def get(self, layout, codec='bf16'):
        with closing(self._db()) as db:
            return self._get(db, layout, codec)

    def put(self, block):
        if self.read_only:
            raise PermissionError('bank was opened for replay')
        if not isinstance(block, Block):
            raise ValueError('expected Block')
        a = block.layout
        with closing(self._db()) as db, db:
            cur = db.execute('INSERT INTO token_block VALUES(?,?,?,?,?) '
                             'ON CONFLICT(key,codec) DO NOTHING',
                             (a.identity, block.codec, dumps(asdict(a)), block.checksum, block.data))
            if cur.rowcount:
                return True
            if self._get(db, a, block.codec) != block:
                raise ValueError('same producer and image layout returned different features')
            return False

    def stats(self):
        with closing(self._db()) as db:
            rows = db.execute('SELECT codec,count(*),sum(length(value)) '
                              'FROM token_block GROUP BY codec ORDER BY codec').fetchall()
        return {c: dict(batches=n, payload_bytes=b) for c, n, b in rows}
