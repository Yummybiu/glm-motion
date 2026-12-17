"""Backfill a simulated review scope from the full set of historically wrong positions."""
import argparse
from collections import Counter
from pathlib import Path

from evidence_glm import write
from procedure_audit import ensure, rows
from review_store import ReviewStore


def one(history):
    frame_ids = [int(Path(r[0]).stem) for r in history]
    ensure(frame_ids == sorted(frame_ids), "Unordered labels")
    states = [list(map(int, r[1:])) for r in history]
    ensure(all(len(r) == 11 and set(r) <= {-1, 0, 1} for r in states), "Bad state code")
    positions = [i for i, col in enumerate(zip(*states)) if -1 in col]
    if not positions:
        return None
    start = next(t for t, r in zip(frame_ids, states) if -1 in r)
    store = ReviewStore()
    try:
        db = store.db
        with db:
            db.execute("INSERT INTO asset VALUES('item',?)", (frame_ids[-1],))
            db.execute("INSERT INTO ticket VALUES('joint','item',?,'open',1)", (start,))
            db.execute("INSERT INTO staff VALUES('inspector','reviewer')")
            for i in positions:
                part = f"part-{i}"
                db.execute("INSERT INTO part VALUES(?,'item',?)", (part, f"position-{i}"))
                db.execute("INSERT INTO scope VALUES('joint',?,'item')", (part,))
                previous = None
                for t, state in zip(frame_ids, states):
                    if state[i] != previous:
                        label = {-1: "incorrect", 0: "unfinished", 1: "correct"}[state[i]]
                        db.execute("INSERT INTO observation VALUES(?,?,?,?,?,1)",
                                   (f"{part}@{t}", part, t, label, "reference"))
                        previous = state[i]
        detail = store.explain("joint")
        parts = detail["parts"]
        any_fixed = any(p["last_repair_evidence"] is not None for p in parts)
        refs = {p["part"]: p["evidence"] for p in parts}
        result = store.approve("inspector", "joint", 1, refs, "submit")
        closed = result["result"] == "closed"
        # An independent check of the SQLite rule against the raw final state.
        ensure(closed == all(states[-1][i] == 1 for i in positions), "Scope logic mismatch")
        return dict(any_fixed=any_fixed, scope_closed=closed, any_fixed_but_open=any_fixed and not closed,
                    error_left=-1 in states[-1], only_unfinished=not closed and -1 not in states[-1])
    finally:
        store.close()


def audit(root):
    paths = sorted(root.rglob("PSR_labels_raw.csv"))
    ensure(len(paths) == len({p.parent.name for p in paths}) == 84, "Need full set")
    counts = Counter(recordings=len(paths))
    for path in paths:
        entry = one(rows(path.read_text(encoding="utf-8-sig")))
        if entry:
            counts.update({"eligible": 1, **{key: int(v) for key, v in entry.items()}})
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.output, audit(args.root))
