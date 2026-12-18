"""Small SQLite teaching example for scoped repair review. No live work-order service.

Verified evidence is ingested by a trusted importer, never via the agent proposal API.
The clock is a frame index within ONE recording. A review covers one or more instances.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS asset(id TEXT PRIMARY KEY, observed_through INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS part(
 id TEXT PRIMARY KEY, asset TEXT NOT NULL REFERENCES asset(id), kind TEXT NOT NULL,
 UNIQUE(id,asset));
CREATE TABLE IF NOT EXISTS observation(
 id TEXT PRIMARY KEY, part TEXT NOT NULL REFERENCES part(id), frame INTEGER NOT NULL CHECK(frame>=0),
 state TEXT NOT NULL CHECK(state IN ('incorrect','unfinished','correct','uncertain')),
 source TEXT NOT NULL, verified INTEGER NOT NULL CHECK(verified IN (0,1)), UNIQUE(part,frame,verified));
CREATE TABLE IF NOT EXISTS ticket(
 id TEXT PRIMARY KEY, asset TEXT NOT NULL REFERENCES asset(id), opened INTEGER NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('open','closed')), revision INTEGER NOT NULL DEFAULT 1,
 UNIQUE(id,asset));
CREATE TABLE IF NOT EXISTS scope(
 ticket TEXT NOT NULL, part TEXT NOT NULL, asset TEXT NOT NULL, PRIMARY KEY(ticket,part),
 FOREIGN KEY(ticket,asset) REFERENCES ticket(id,asset),
 FOREIGN KEY(part,asset) REFERENCES part(id,asset));
CREATE TABLE IF NOT EXISTS staff(
 actor TEXT PRIMARY KEY, role TEXT NOT NULL CHECK(role IN ('agent','reviewer')));
CREATE TABLE IF NOT EXISTS proposal(
 id INTEGER PRIMARY KEY, ticket TEXT NOT NULL REFERENCES ticket(id), revision INTEGER NOT NULL,
 actor TEXT NOT NULL REFERENCES staff(actor), frame INTEGER NOT NULL, evidence TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS receipt(
 request_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, ticket TEXT NOT NULL REFERENCES ticket(id),
 actor TEXT NOT NULL REFERENCES staff(actor), frame INTEGER NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit(
 seq INTEGER PRIMARY KEY, actor TEXT NOT NULL, operation TEXT NOT NULL, ticket TEXT NOT NULL,
 frame INTEGER NOT NULL, result TEXT NOT NULL, details TEXT NOT NULL);
"""


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class ReviewStore:
    def __init__(self, path=":memory:", *, readonly=False):
        if readonly:
            self.db = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True, timeout=10)
            self.db.execute("PRAGMA foreign_keys=ON")
        else:
            self.db = sqlite3.connect(path, timeout=10)
            self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    def _ticket(self, ticket):
        row = self.db.execute(
            "SELECT t.asset,t.opened,t.status,t.revision,a.observed_through "
            "FROM ticket t JOIN asset a ON t.asset=a.id WHERE t.id=?", (ticket,)).fetchone()
        if not row:
            raise ValueError("unknown ticket")
        return row

    def _log(self, actor, op, ticket, frame, code, details):
        self.db.execute("INSERT INTO audit(actor,operation,ticket,frame,result,details) VALUES(?,?,?,?,?,?)",
                        (actor, op, ticket, frame, code, compact(details)))

    def explain(self, ticket, as_of=None):
        """Read only. Historical evidence alone, never reconstruct a past ticket status."""
        asset, opened, status, revision, clock = self._ticket(ticket)
        when = clock if as_of is None else as_of
        if not opened <= when <= clock:
            raise ValueError("outside known timeline")
        query = ("SELECT s.part,p.kind,o.id,o.frame,o.state,o.source FROM scope s "
                 "JOIN part p ON p.id=s.part LEFT JOIN observation o ON o.id=("
                 "SELECT id FROM observation WHERE part=s.part AND verified=1 AND frame<=? "
                 "ORDER BY frame DESC LIMIT 1) WHERE s.ticket=? ORDER BY s.part")
        parts = []
        for part, kind, obs, frame, state, origin in self.db.execute(query, (when, ticket)):
            ready = obs is not None and frame >= opened and state == "correct"
            # Include the last observation at opening; never use a future frame.
            timeline = self.db.execute(
                "SELECT id,frame,state FROM observation WHERE part=? AND verified=1 AND frame<=? "
                "AND (frame>? OR frame=(SELECT MAX(frame) FROM observation "
                "WHERE part=? AND verified=1 AND frame<=?)) ORDER BY frame",
                (part, when, opened, part, opened))
            repair, error = None, None
            for oid, fid, value in timeline:
                if value == "incorrect":
                    error = oid
                elif value == "correct" and error:
                    repair = [error, oid]
                    error = None
            parts.append(dict(part=part, kind=kind, evidence=obs, frame=frame,
                              state=state or "unknown", source=origin, ready=ready,
                              last_repair_evidence=repair))
        return dict(ticket=ticket, asset=asset, at=when, revision_now=revision, status_now=status,
                    parts=parts, scope_satisfied=bool(parts) and all(p["ready"] for p in parts))

    def propose(self, actor, ticket, evidence):
        """Untrusted suggestion, including free-form model output. Cannot change state."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            _, _, status, rev, frame = self._ticket(ticket)
            if status != "open":
                raise ValueError("closed ticket")
            pk = self.db.execute("INSERT INTO proposal(ticket,revision,actor,frame,evidence) "
                                 "VALUES(?,?,?,?,?)", (ticket, rev, actor, frame, compact(evidence))).lastrowid
            self._log(actor, "propose", ticket, frame, "recorded", {"proposal": pk})
            return pk

    def approve(self, actor, ticket, revision, evidence, request_id):
        """The server supplies actor from a trusted session. Never take it from generated text."""
        if not request_id or not isinstance(evidence, dict):
            raise ValueError("need a request key and a per-part evidence mapping")
        payload = dict(actor=actor, ticket=ticket, revision=revision, evidence=evidence)
        digest = hashlib.sha256(compact(payload).encode()).hexdigest()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            _, _, status, rev, now = self._ticket(ticket)
            def reject(code):
                self._log(actor, "approve", ticket, now, code, payload)
                return dict(result=code, ticket=ticket, revision=rev)
            role = self.db.execute("SELECT role FROM staff WHERE actor=?", (actor,)).fetchone()
            if role != ("reviewer",):
                return reject("forbidden")
            old = self.db.execute("SELECT fingerprint,body FROM receipt WHERE request_id=?",
                                  (request_id,)).fetchone()
            if old:
                if old[0] != digest:
                    return reject("key_conflict")
                self._log(actor, "approve", ticket, now, "replayed", {"request": request_id})
                return json.loads(old[1])
            if rev != revision or status != "open":
                return reject("stale_ticket")
            current = self.explain(ticket)
            expected = {r["part"]: r["evidence"] for r in current["parts"]}
            if expected.keys() != evidence.keys() or not expected:
                return reject("scope_mismatch")
            if evidence != expected:
                return reject("wrong_or_stale_evidence")
            if not current["scope_satisfied"]:
                return reject("unresolved")
            updated = self.db.execute("UPDATE ticket SET status='closed',revision=revision+1 "
                                      "WHERE id=? AND status='open' AND revision=?", (ticket, revision))
            if updated.rowcount != 1:
                raise RuntimeError("ticket changed")
            body = dict(result="closed", ticket=ticket, revision=rev+1, request=request_id,
                        evidence=evidence, as_of=now)
            self.db.execute("INSERT INTO receipt VALUES(?,?,?,?,?,?)",
                            (request_id, digest, ticket, actor, now, compact(body)))
            self._log(actor, "approve", ticket, now, "closed", body)
            return body


def seed(store, events, name, end, source):
    """A two-fault review, not an exhaustive inspection or any real authorization."""
    db = store.db
    with db:
        db.execute("INSERT INTO asset VALUES(?,?)", (name, end))
        db.executemany("INSERT INTO staff VALUES(?,?)", [("assistant", "agent"), ("inspector", "reviewer")])
        for label, kind in (("front", "front_chassis"), ("rear", "rear_wheel_assembly")):
            db.execute("INSERT INTO part VALUES(?,?,?)", (label, name, kind))
        for part, frame, state in events:
            db.execute("INSERT INTO observation VALUES(?,?,?,?,?,1)",
                       (f"{part}@{frame}", part, frame, state, source))
        for ticket, parts in [("T1", ["front"]), ("T2", ["rear"]), ("T3", ["front", "rear"])]:
            db.execute("INSERT INTO ticket VALUES(?,?,?,'open',1)", (ticket, name, 1566))
            db.executemany("INSERT INTO scope VALUES(?,?,?)", [(ticket, p, name) for p in parts])


def recording_events(path):
    """Local replay of one published example, with explicit mapping of two state positions."""
    if path.parent.name != "03_assy_1_3" or path.name != "PSR_labels_raw.csv":
        raise ValueError("Only the checked example 03_assy_1_3 is supported")
    history = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))
    events = []
    for index, part in ((2, "front"), (11, "rear")):
        previous = None
        for row in history:
            frame = int(Path(row[0]).stem)
            if row[index] != previous:
                state = {"0": "unfinished", "1": "correct", "-1": "incorrect"}[row[index]]
                events.append((part, frame, state))
                previous = row[index]
    return events, int(Path(history[-1][0]).stem)


def model_proposal(path, name, end):
    """Extract observations from the local replay. Do not give the agent reference labels."""
    records = json.loads(path.read_bytes())
    matches = [r for r in records.values() if r["clip"] == name]
    if len(matches) != 1:
        raise ValueError("Ambiguous recording")
    row = matches[0]
    a, b = row["selected"]
    times = row["times"]
    if not (1 <= a <= 3 < b <= 6 and len(times) == 6 and times == sorted(set(times))
            and 0 <= times[0] <= times[-1] <= end):
        raise ValueError("Invalid evidence times")
    data = row["generated"]["native"]
    return dict(recording=name, claim="any_part_repaired", part=None, source="GLM-4.6V-Flash",
                window=[times[0], times[-1]], selected_frames=[times[a-1], times[b-1]],
                answers=[data["first"], data["second"]], chinese=row.get("chinese", {}).get("native"),
                recommendation="review", verified=False)


def replay(db_path, csv_path=None, scored=None):
    if csv_path:
        events, last = recording_events(csv_path)
        source, name = "reference_state_annotation", "03_assy_1_3"
    else:
        events = [("front", 1000, "incorrect"), ("rear", 1500, "incorrect"),
                  ("front", 2050, "unfinished"), ("front", 2350, "correct")]
        source, name, last = "synthetic", "demo-unit", 2600
    store = ReviewStore(db_path)
    try:
        seed(store, events, name, last, source)
        front = store.explain("T1")["parts"][0]["evidence"]
        rear = store.explain("T2")["parts"][0]["evidence"]
        early = store.explain("T1", 1600)["parts"][0]["evidence"]
        one, both = {"front": front}, {"front": front, "rear": rear}
        suggestion = model_proposal(scored, name, last) if scored else {"suggestion": "verify", "ref": front}
        tool = store.propose("assistant", "T3" if scored else "T1", suggestion)
        actions = [
            store.approve("assistant", "T1", 1, one, "test-denied"),
            store.approve("inspector", "T2", 1, {"rear": front}, "test-wrong"),
            store.approve("inspector", "T1", 1, {"front": early}, "test-old"),
            store.approve("inspector", "T3", 1, one, "test-short"),
            store.approve("inspector", "T3", 1, both, "test-full"),
            store.approve("inspector", "T1", 1, one, "close-front"),
            store.approve("inspector", "T1", 1, one, "close-front"),
            store.approve("inspector", "T1", 1, one, "stale"),
            store.approve("inspector", "T3", 1, both, "close-front")]
        return dict(source=source, simulated=True, proposal=tool, suggestion=suggestion, receipts=actions,
                    trace=[store.explain("T3", n) for n in (1600, 2200, last)],
                    tickets=[store.explain(t) for t in ("T1", "T2", "T3")],
                    writes=store.db.execute("SELECT count(*) FROM receipt").fetchone()[0],
                    audit=list(store.db.execute("SELECT actor,operation,ticket,result FROM audit ORDER BY seq")))
    finally:
        store.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--database", type=Path, help="New SQLite file, defaults to in-memory")
    cli.add_argument("--recording", type=Path, help="Optional local reference PSR_labels_raw.csv")
    cli.add_argument("--scored", type=Path, help="Optional local scored.json to import one GLM proposal")
    args = cli.parse_args()
    if args.database and args.database.exists():
        cli.error("Use a new path to preserve earlier runs")
    if args.scored and not args.recording:
        cli.error("Use --scored with --recording")
    print(json.dumps(replay(args.database or ":memory:", args.recording, args.scored), indent=2))
