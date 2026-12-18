"""Local equipment review ontology. Recording-scoped mount, occupancy event and serial are distinct."""
from review_store import ReviewStore
from position_queries import OPERATIONS
from contact_track import require

STATES = {-1: "incorrect", 0: "unfinished", 1: "correct"}
SLOTS = (5, 6)
SCHEMA = """
CREATE TABLE IF NOT EXISTS installation(
  id TEXT PRIMARY KEY, asset TEXT NOT NULL, part TEXT NOT NULL, at_frame INTEGER NOT NULL,
  observation TEXT NOT NULL REFERENCES observation(id), UNIQUE(asset,at_frame,part),
  FOREIGN KEY(part,asset) REFERENCES part(id,asset));
CREATE TABLE IF NOT EXISTS inspection(
  ticket TEXT PRIMARY KEY REFERENCES ticket(id), first_event TEXT NOT NULL REFERENCES installation(id),
  last_event TEXT NOT NULL REFERENCES installation(id), complete INTEGER NOT NULL CHECK(complete IN (0,1)));
CREATE TABLE IF NOT EXISTS capture(
  asset TEXT NOT NULL REFERENCES asset(id), frame INTEGER NOT NULL, digest TEXT NOT NULL,
  PRIMARY KEY(asset,frame), UNIQUE(asset,frame,digest));
CREATE TABLE IF NOT EXISTS candidate_link(
  ticket TEXT PRIMARY KEY, asset TEXT NOT NULL, frame1 INTEGER NOT NULL, frame2 INTEGER NOT NULL,
  old_x REAL NOT NULL, old_y REAL NOT NULL, new_x REAL NOT NULL, new_y REAL NOT NULL,
  supported INTEGER NOT NULL CHECK(supported IN (0,1)),
  FOREIGN KEY(ticket,asset) REFERENCES ticket(id,asset),
  FOREIGN KEY(asset,frame1) REFERENCES capture(asset,frame),
  FOREIGN KEY(asset,frame2) REFERENCES capture(asset,frame), CHECK(frame2>frame1));
CREATE TABLE IF NOT EXISTS visual_claim(
  ticket TEXT NOT NULL, asset TEXT NOT NULL, source TEXT NOT NULL, frame1 INTEGER NOT NULL, frame2 INTEGER NOT NULL,
  relation TEXT NOT NULL CHECK(relation IN ('same','different','unknown')), PRIMARY KEY(ticket,source),
  FOREIGN KEY(ticket,asset) REFERENCES ticket(id,asset),
  FOREIGN KEY(asset,frame1) REFERENCES capture(asset,frame),
  FOREIGN KEY(asset,frame2) REFERENCES capture(asset,frame), CHECK(frame2>frame1));
CREATE TABLE IF NOT EXISTS serial_scan(
  event TEXT PRIMARY KEY REFERENCES installation(id), serial TEXT NOT NULL CHECK(length(trim(serial))>0),
  source TEXT NOT NULL, available_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS removal(
  observation TEXT PRIMARY KEY REFERENCES observation(id), step INTEGER NOT NULL CHECK(step IN (17,20)));
CREATE TRIGGER IF NOT EXISTS check_removal BEFORE INSERT ON removal
WHEN NOT EXISTS(SELECT 1 FROM observation o JOIN part p ON o.part=p.id
 WHERE o.id=NEW.observation AND o.verified=1 AND o.state='unfinished'
 AND p.id=p.asset||'/'||CASE NEW.step WHEN 17 THEN '5' ELSE '6' END)
BEGIN SELECT RAISE(ABORT, 'removal must match its position and annotated change'); END;
CREATE TRIGGER IF NOT EXISTS check_scan BEFORE INSERT ON serial_scan
WHEN NOT EXISTS(SELECT 1 FROM installation i JOIN asset a ON i.asset=a.id
 WHERE i.id=NEW.event AND NEW.available_at BETWEEN i.at_frame AND a.observed_through)
BEGIN SELECT RAISE(ABORT, 'scan outside known timeline'); END;
CREATE TRIGGER IF NOT EXISTS check_install BEFORE INSERT ON installation
WHEN NOT EXISTS(SELECT 1 FROM observation o JOIN part p ON o.part=p.id
 WHERE o.id=NEW.observation AND o.verified=1 AND o.part=NEW.part AND p.asset=NEW.asset
 AND o.frame=NEW.at_frame AND o.state IN ('correct','incorrect'))
BEGIN SELECT RAISE(ABORT, 'installation must cite a verified observation here'); END;
CREATE TRIGGER IF NOT EXISTS check_pair BEFORE INSERT ON inspection
WHEN NOT EXISTS(SELECT 1 FROM ticket t JOIN installation a ON t.asset=a.asset
 JOIN installation b ON t.asset=b.asset WHERE t.id=NEW.ticket AND a.id=NEW.first_event
 AND b.id=NEW.last_event AND t.opened=a.at_frame AND a.at_frame<b.at_frame)
BEGIN SELECT RAISE(ABORT, 'event pair outside scope or reversed'); END;
"""


class PositionStore(ReviewStore):
    def __init__(self, path=":memory:", *, readonly=False):
        super().__init__(path, readonly=readonly)
        if not readonly:
            self.db.executescript(SCHEMA)

    def add(self, asset, rows, events, *, complete=True, through=None, removals=()):
        """Trusted import of changes only. Frame zero is context, never an inferred installation."""
        require(asset and rows and events and all(x[0] < y[0] for x, y in zip(events, events[1:])))
        require(all(x[0] <= y[0] for x, y in zip(rows, rows[1:])))
        require(all(r[1] in SLOTS and r[2] in STATES and r[0] >= 0 for r in rows))
        require(all(t in rows and t[2] for t in events))
        through = rows[-1][0] if through is None else through
        require(through >= rows[-1][0])
        db = self.db
        with db:
            db.execute("INSERT INTO asset VALUES(?,?)", (asset, through))
            db.executemany("INSERT OR IGNORE INTO staff VALUES(?,?)",
                           [("assistant", "agent"), ("inspector", "reviewer")])
            for j in SLOTS:
                db.execute("INSERT INTO part VALUES(?,?,?)", (f"{asset}/{j}", asset, "pin_mount"))
            for t, j, value in rows:
                part = f"{asset}/{j}"
                db.execute("INSERT INTO observation VALUES(?,?,?,?,?,1)",
                           (f"{part}@{t}", part, t, STATES[value], "annotated_state"))
            for t, j, _ in events:
                part = f"{asset}/{j}"
                db.execute("INSERT INTO installation VALUES(?,?,?,?,?)",
                           (f"{asset}#{t}", asset, part, t, f"{part}@{t}"))
            for t, step in removals:
                db.execute("INSERT INTO removal VALUES(?,?)", (f"{asset}/{step//3}@{t}", step))
            for (a, _, _), (b, _, _) in zip(events, events[1:]):
                ticket = f"{asset}.{a}.{b}"
                db.execute("INSERT INTO ticket VALUES(?,?,?,'open',1)", (ticket, asset, a))
                db.executemany("INSERT INTO scope VALUES(?,?,?)",
                               [(ticket, f"{asset}/{j}", asset) for j in SLOTS])
                db.execute("INSERT INTO inspection VALUES(?,?,?,?)",
                           (ticket, f"{asset}#{a}", f"{asset}#{b}", int(complete)))

    def pair(self, ticket):
        data = self.db.execute(
            "SELECT t.asset,a.at_frame,b.at_frame,a.part,b.part,a.id,b.id,x.complete "
            "FROM inspection x JOIN ticket t ON t.id=x.ticket "
            "JOIN installation a ON x.first_event=a.id JOIN installation b ON x.last_event=b.id "
            "WHERE t.id=?", (ticket,)).fetchone()
        if not data:
            raise ValueError("unknown review")
        return data

    def explain(self, ticket, as_of=None):
        """Missing intervals can hide a disassembly. Block both preview and transactional approval."""
        view = super().explain(ticket, as_of)
        _, _, end, *_, complete = self.pair(ticket)
        view["history_complete"] = bool(complete)
        if not complete or view["at"] < end or len(view["parts"]) != len(SLOTS):
            view["scope_satisfied"] = False
            for row in view["parts"]:
                row["ready"] = False
        return view

    def attach(self, ticket, frames, digests, relation, source):
        """Unverified model evidence. No UPDATE on observations or review decisions."""
        asset, a, b, *_ = self.pair(ticket)
        require(len(frames) == len(digests) == 2 and all(abs(t-u) <= 15 for t, u in zip((a, b), frames)))
        require(0 <= frames[0] < frames[1] <= self._ticket(ticket)[-1])
        require(all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in digests))
        with self.db:
            for t, h in zip(frames, digests):
                self.db.execute("INSERT OR IGNORE INTO capture VALUES(?,?,?)", (asset, t, h))
                require(self.db.execute("SELECT digest FROM capture WHERE asset=? AND frame=?",
                                        (asset, t)).fetchone() == (h,))
            self.db.execute("INSERT INTO visual_claim VALUES(?,?,?,?,?,?)",
                            (ticket, asset, source, *frames, relation))

    def query(self, ticket, operation, *, as_of=None):
        """As-of read of an event pair. No future captures or serial inferences from mounts."""
        asset, a, b, p, q, first, last, complete = self.pair(ticket)
        limit = self._ticket(ticket)[-1]
        now = b if as_of is None else as_of
        require(a <= now <= limit)
        def result(value, evidence=()):
            return dict(operation=operation, value=value, evidence=list(evidence), at=now)
        if operation not in OPERATIONS or operation == "review":
            return result("human")
        if now < b:
            return result("await_event")
        if operation == "serial":
            rows = self.db.execute("SELECT event,serial FROM serial_scan WHERE event IN (?,?) AND available_at<=?",
                                   (first, last, now)).fetchall()
            if len(rows) != 2:
                return result("require_scan")
            return result("same" if rows[0][1] == rows[1][1] else "different", [first, last])
        if operation == "place":
            return result("same" if p == q else "different", [first, last])
        if operation == "episode":
            gap = self.db.execute(
                "SELECT id FROM observation WHERE part=? AND verified=1 AND frame>? AND frame<=? "
                "AND state='unfinished' ORDER BY frame LIMIT 1", (p, a, b)).fetchone()
            if gap:
                record = result("interrupted", [first, gap[0], last])
                step = self.db.execute("SELECT step FROM removal WHERE observation=?", gap).fetchone()
                record["gap_source"] = "annotated_removal" if step else "state_only"
                return record
            if not complete or p == q:
                return result("need_history")
            return result("continuous", [first, last])
        if not complete:
            return result("need_history")
        rows = self.explain(ticket, now)["parts"]
        if operation == "status":
            r = next(x for x in rows if x["part"] == p)
            return result(r["state"], [r["evidence"]] if r["evidence"] else [])
        eligible = all(r["ready"] for r in rows) and len(rows) == 2
        return result("eligible" if eligible else "blocked", [r["evidence"] for r in rows if r["evidence"]])

    def reconcile(self, ticket, *, as_of=None):
        """Visual proposal for an operator. Conflicting or future claims cannot be promoted."""
        record = self.query(ticket, "place", as_of=as_of)
        if record["value"] == "await_event":
            return "await_event"
        claims = {v for v, in self.db.execute(
            "SELECT relation FROM visual_claim WHERE ticket=? AND frame2<=?", (ticket, record["at"]))}
        if not claims or "unknown" in claims:
            return "need_evidence"
        if claims != {record["value"]}:
            return "conflict"
        return "consistent"

    def locate(self, ticket, *, as_of=None):
        """The prior detector proposes regions only for a switch, never a physical serial."""
        rec = self.query(ticket, "place", as_of=as_of)
        if rec["value"] != "different":
            return dict(result="await_event" if rec["value"] == "await_event" else "same_mount")
        candidate = self.db.execute(
            "SELECT frame1,frame2,old_x,old_y,new_x,new_y,supported FROM candidate_link "
            "WHERE ticket=? AND frame2<=?", (ticket, rec["at"])).fetchone()
        if not candidate:
            return dict(result="no_link")
        _, a, b, *_ = self.pair(ticket)
        f, g, x, y, u, v, supported = candidate
        if abs(f-a) > 15 or abs(g-b) > 15:
            return dict(result="time_mismatch")
        if not supported or (x-u)**2+(y-v)**2 <= 24**2:
            return dict(result="weak_link")
        return dict(result="candidate_only", frame=g, old=[x, y], new=[u, v], verified=False)

    def dispatch(self, ticket, operation, *, as_of=None):
        """No write capability. A caller supplies one validated operation, never an actor or arbitrary SQL."""
        if not isinstance(operation, str) or operation not in OPERATIONS:
            operation = "review"
        result = self.query(ticket, operation, as_of=as_of)
        result["ticket"] = ticket
        result["physical_identity_verified"] = operation == "serial" and result["value"] in ("same", "different")
        if operation == "place":
            result["visual_check"] = self.reconcile(ticket, as_of=as_of)
            result["regions"] = self.locate(ticket, as_of=as_of)
        return result


def flat(rows, a, b, operation):
    """Same information and explicit procedural logic without SQL or graph traversal."""
    prior = [r for r in rows if r[0] <= b[0]]
    if operation == "place":
        return "same" if a[1] == b[1] else "different"
    if operation == "episode":
        removed = any(t > a[0] and j == a[1] and value == 0 for t, j, value in prior)
        return "interrupted" if removed else ("need_history" if a[1] == b[1] else "continuous")
    latest = {j: (t, v) for t, j, v in prior}
    if operation == "status":
        return STATES[latest[a[1]][1]]
    if operation == "scope":
        return "eligible" if all(latest[j][0] >= a[0] and latest[j][1] == 1 for j in SLOTS) else "blocked"
    return "require_scan" if operation == "serial" else "human"
