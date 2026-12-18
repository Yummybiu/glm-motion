"""A frozen candidate inventory catches evidence lost *after* indexing, not unseen actions."""
import argparse
from collections import Counter
from pathlib import Path

from evidence_glm import sha, write
from procedure_audit import ensure
from review_store import ReviewStore, compact
from wheel_review import NAMES, PARTS, init_tickets, recommend
from wheel_score import read


def snapshot(packets, path):
    """Run during a trusted ingestion step only. No part labels are used."""
    if path.exists():
        raise FileExistsError(path)
    store = ReviewStore(path)
    try:
        init_tickets(store, packets)
        with store.db as db:
            db.execute("CREATE TABLE inventory(asset TEXT REFERENCES asset(id), candidate TEXT PRIMARY KEY,"
                       " digest TEXT NOT NULL)")
            for key, p in packets.items():
                ensure(key == p["candidate"], "Invalid key")
                db.execute("INSERT INTO inventory VALUES(?,?,?)",
                           (p["asset"], key, sha(compact(p).encode())))
            db.execute("CREATE TABLE original(ticket TEXT PRIMARY KEY REFERENCES ticket(id),"
                       " policy TEXT NOT NULL, chosen TEXT REFERENCES inventory(candidate))")
            for asset in sorted({p["asset"] for p in packets.values()}):
                for part in PARTS:
                    r = recommend(store, packets, asset, part)
                    db.execute("INSERT INTO original VALUES(?,?,?)",
                               (r["ticket"], r["policy"], (r["evidence"] or {}).get("candidate")))
    finally:
        store.close()


def checked(store, packets, asset, part, rule="open", *, allow_partial=False):
    """Accept only the evidence the ticket references. Never add state or approve."""
    ensure(part in PARTS, "Bad part")
    tid = f"{asset}:{part}"
    context = store.explain(tid)
    ensure(context["asset"] == asset and [p["part"] for p in context["parts"]] == [f"{asset}/{part}"],
           "Wrong ticket scope")
    expected = dict(store.db.execute("SELECT candidate,digest FROM inventory WHERE asset=?", (asset,)))
    received = {k: sha(compact(v).encode()) for k, v in packets.items() if v["asset"] == asset}
    if not expected or expected != received:
        # An unavailable conflicting candidate must never turn an abstention into a new recommendation.
        if allow_partial and received and received.items() < expected.items():
            original = store.db.execute("SELECT chosen FROM original WHERE ticket=? AND policy=?",
                                        (tid, rule)).fetchone()
            if original and original[0] in received:
                current = recommend(store, packets, asset, part, rule)
                if (current["evidence"] or {}).get("candidate") == original[0]:
                    return dict(current, reason="unchanged_suggestion", missing=len(expected)-len(received))
        return dict(ticket=tid, requested_part=part, action="manual_review", reason="inventory_changed",
                    missing=len(expected.keys()-received.keys()), extra=len(received.keys()-expected.keys()),
                    changed=sum(received[k] != expected[k] for k in received.keys() & expected.keys()),
                    verified=False, evidence=None)
    return recommend(store, packets, asset, part, rule)


def replay(folder, path):
    """Score with a separate key only after decisions. No detector or GLM calls are needed."""
    from wheel_matched_score import questions
    packets = read(folder/"matched_index.json")
    keys = read(folder/"matched_key.json")
    ensure(set(keys) == set(packets), "Missing inputs")
    store = ReviewStore(path, readonly=True)
    counts = Counter()
    try:
        for ids, part, target, _ in questions(keys):
            candidates = {k: packets[k] for k in ids}
            asset = candidates[target]["asset"]
            original = recommend(store, candidates, asset, part)
            ensure(checked(store, candidates, asset, part) == original, "Intact query drift")
            counts["intact"] += 1
            for removed in ids:
                partial = {k: p for k, p in candidates.items() if k != removed}
                kind = "target" if target == removed else "nontarget"
                counts[kind+"_removed"] += 1
                first = recommend(store, partial, asset, part)
                if first["evidence"]:
                    result = "right" if first["evidence"]["candidate"] == target else "wrong"
                    counts[kind+"_unguarded_"+result] += 1
                    if not original["evidence"]:
                        counts[kind+"_new_"+result] += 1
                now = checked(store, partial, asset, part)
                ensure(now.get("reason") == "inventory_changed" and not now["evidence"], "Unexpected promotion")
                counts[kind+"_guarded_manual"] += 1
                kept = checked(store, partial, asset, part, allow_partial=True)
                if kept["evidence"]:
                    ensure(original["evidence"] == kept["evidence"] == first["evidence"],
                           "New evidence recommended after deletion")
                    counts[kind+"_retained_"+("right" if kept["evidence"]["candidate"] == target else "wrong")] += 1
                else:
                    counts[kind+"_partial_manual"] += 1
    finally:
        store.close()
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("--create", action="store_true")
    cli.add_argument("--allow-partial", action="store_true", help="Only retain unchanged suggestions")
    cli.add_argument("--asset")
    cli.add_argument("--part", choices=tuple(NAMES))
    cli.add_argument("--replay", type=Path)
    args = cli.parse_args()
    packets = read(args.folder/"matched_index.json")
    if args.create:
        snapshot(packets, args.snapshot)
    if args.replay:
        write(args.replay, replay(args.folder, args.snapshot))
    if args.asset and args.part:
        store = ReviewStore(args.snapshot, readonly=True)
        try:
            print(compact(checked(store, packets, args.asset, NAMES[args.part], allow_partial=args.allow_partial)))
        finally:
            store.close()
    elif not (args.create or args.replay):
        cli.error("Choose --create, --replay or --asset and --part")
