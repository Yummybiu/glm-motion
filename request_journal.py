"""A small SQLite journal for replayable, read-only inference requests.

The idempotency boundary is the committed result. An expired lease or a crash
after inference can lead to duplicate compute. Do not use this for irreversible
operations. Supply a private path and a per-caller namespace.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import secrets
import sqlite3
import time


class Conflict(Exception):
    """A key has already been used for another request or revision."""


class Busy(Exception):
    """A different worker holds an unexpired lease."""


class LeaseLost(Exception):
    """The result belongs to a superseded attempt."""


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def signature(value):
    return hashlib.sha256(dumps(value).encode("utf-8")).hexdigest()


def _check_id(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", key):
        raise ValueError("invalid key")


class Journal:
    def __init__(self, path, *, clock=time.time):
        self.path = Path(path).resolve()
        self.clock = clock
        with self._open() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    namespace TEXT NOT NULL, rid TEXT NOT NULL, spec TEXT NOT NULL,
                    attempt INTEGER NOT NULL, owner TEXT, expires REAL,
                    result TEXT, PRIMARY KEY(namespace,rid));
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, namespace TEXT NOT NULL, rid TEXT NOT NULL,
                    attempt INTEGER NOT NULL, event TEXT NOT NULL, when_s REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS events_lookup ON events(namespace,rid,seq);
            """)

    @contextmanager
    def _open(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def _txn(self):
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.rollback()
                raise
            else:
                db.commit()

    def _record(self, db, pair, n, event):
        db.execute("INSERT INTO events(namespace,rid,attempt,event,when_s) "
                   "VALUES(?,?,?,?,?)", (*pair, n, event, self.clock()))

    def history(self, namespace, rid):
        _check_id(namespace)
        _check_id(rid)
        with self._open() as db:
            return db.execute("SELECT attempt,event,when_s FROM events "
                              "WHERE namespace=? AND rid=? ORDER BY seq",
                              (namespace, rid)).fetchall()

    def run(self, namespace, rid, spec, fn, lease=120):
        """Return (JSON value, was_replayed, attempt). Never hold a lock while computing.

        The spec should include all settings that affect results, including
        immutable dataset, prompt, model, and policy versions.
        """
        _check_id(namespace)
        _check_id(rid)
        if type(lease) not in (int, float) or not 0 < lease <= 86400:
            raise ValueError("invalid lease")
        key = signature(spec)
        pair = namespace, rid
        owner = secrets.token_hex(16)
        with self._txn() as db:
            row = db.execute("SELECT spec,attempt,owner,expires,result FROM tasks "
                             "WHERE namespace=? AND rid=?", pair).fetchone()
            now = self.clock()
            if row is None:
                n = 1
                db.execute("INSERT INTO tasks VALUES(?,?,?,?,?,?,NULL)",
                           (*pair, key, n, owner, now + lease))
            else:
                other, n, held, expires, result = row
                if key != other:
                    raise Conflict
                if result is not None:
                    self._record(db, pair, n, "replay")
                    return json.loads(result), True, n
                if held is not None:
                    if now < expires:
                        raise Busy
                    self._record(db, pair, n, "expired")
                n += 1
                db.execute("UPDATE tasks SET attempt=?,owner=?,expires=? "
                           "WHERE namespace=? AND rid=?",
                           (n, owner, now + lease, *pair))
            self._record(db, pair, n, "started")
        try:
            payload = dumps(fn())
        except BaseException:
            self._close_attempt(pair, n, owner, None)
            raise
        if not self._close_attempt(pair, n, owner, payload):
            raise LeaseLost
        return json.loads(payload), False, n

    def _close_attempt(self, pair, n, owner, payload):
        with self._txn() as db:
            cur = db.execute("UPDATE tasks SET result=?,owner=NULL,expires=NULL "
                             "WHERE namespace=? AND rid=? AND owner=? AND attempt=?",
                             (payload, *pair, owner, n))
            if cur.rowcount != 1:
                self._record(db, pair, n, "superseded")
                return False
            self._record(db, pair, n, "failed" if payload is None else "committed")
            return True
