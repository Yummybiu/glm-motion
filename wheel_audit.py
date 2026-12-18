"""Verify indexed evidence, replay read-only work orders, export aggregate metrics only."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from procedure_audit import ensure
from review_store import ReviewStore
from wheel_matched_score import questions, report, select, signals
from wheel_review import PARTS, recommend, verify_frames
from wheel_score import read, scores
from wheel_calibrate import report as calibrate
from wheel_stress import score as stress
from wheel_guard import replay


def paired(outcomes):
    totals = defaultdict(int)
    for person, change in outcomes:
        totals[person] += change
    return dict(gained=sum(v > 0 for _, v in outcomes), lost=sum(v < 0 for _, v in outcomes),
                people_up=sum(x > 0 for x in totals.values()), people_down=sum(x < 0 for x in totals.values()),
                people_unchanged=sum(x == 0 for x in totals.values()))


def diagnostics(meta, packets):
    """Post-hoc contrasts. Exclude the requested target without re-scoring remaining windows."""
    changes = defaultdict(list)
    exposed = Counter()
    capped = defaultdict(list)
    for ids, side, target, other in questions(meta):
        known = [packets[t] for t in ids]
        removed = [packets[t] for t in ids if t != target]
        person = meta[target]["person"]
        def call(pool, name):
            picked = select(pool, side, name)
            return picked["candidate"] if picked else None
        a, b = call(known, "open"), call(removed, "open")
        for key in ("clip", "local_clip", "two_clip", "scoped", "open"):
            u, v = call(known, key), call(removed, key)
            exposed[key] += int(u is None and v is not None)
            if u:
                margin = min((packets[u]["clip"]-x["clip"])*(1 if side == "front" else -1)
                             for x in known if x["candidate"] != u)
                capped[key].append((-margin, u, side, u == target))
            if key != "open":
                changes["hits_vs_"+key].append((person, int(a == target)-int(u == target)))
                changes["missing_avoided_vs_"+key].append((person, int(v is not None)-int(b is not None)))
        s = packets[target]
        ref = packets[other]
        g = int(mean(s["scope"]) > mean(ref["scope"]))
        changes["scope_rank_vs_clip"].append((person, g-int(s["clip_scope"] > ref["clip_scope"])))
        changes["scope_rank_vs_dark"].append((person, g-int(s["dark"] > ref["dark"])))
        changes["scope_rank_vs_later"].append((person, g-int(meta[target]["time"] > meta[other]["time"])))
    n = len(capped["open"])
    return dict(paired={k: paired(v) for k, v in changes.items()},
                new_wrong_on_deletion=dict(exposed), cap=n,
                correct_capped_by_rgb_gap={k: sum(r[-1] for r in sorted(v)[:n]) for k, v in capped.items()
                                           if len(v) >= n})


def verify_db(bank, path, policy="open"):
    store = ReviewStore(path, readonly=True)
    try:
        proposals = dict(store.db.execute("SELECT ticket,evidence FROM proposal"))
        count = store.db.execute("SELECT count(*) FROM proposal").fetchone()[0]
        n = 0
        for vehicle in sorted({p["asset"] for p in bank.values()}):
            for side in PARTS:
                item = recommend(store, bank, vehicle, side, policy)
                data = json.loads(proposals[item["ticket"]])
                ensure(all(data[k] == v for k, v in item.items()), "Proposal replay mismatch")
                ensure(not item["verified"] and not store.explain(item["ticket"])["scope_satisfied"],
                       "Proposal was treated as verified evidence")
                n += 1
        ensure(n == len(proposals) == count, "Proposal count mismatch")
        ensure(store.db.execute("SELECT count(*) FROM ticket WHERE status!='open'").fetchone()[0] == 0,
               "Unexpected approval")
        ensure(store.db.execute("SELECT count(*) FROM observation").fetchone()[0] == 0,
               "Unexpected observation")
        return n
    finally:
        store.close()


def prove(folder, db, source, root):
    bank = read(folder/source)
    matched = source == "matched_index.json"
    archive = folder/("matched.zip" if matched else "views.zip")
    n = sum(verify_frames(packet, [archive], root) for packet in bank.values())
    return dict(source_frames=n, exact_views=2*n, proposals=verify_db(bank, db))


def aggregate(dev, test, previous, recordings):
    data = {}
    for name, folder in (("development", dev), ("check", test)):
        sc = scores(folder)
        ensure(sc == read(folder/"counts.json"), "Scores changed")
        cal = calibrate(folder, dev, previous if name == "check" else None)
        orig = read(folder/"calibration.json")
        ensure(cal == {k: v for k, v in orig.items() if k != "simulation"}, "Offset drift")
        data[name] = dict(scores=sc, calibration=orig)
    data["coco"] = read(test/"coco_counts.json")
    data["stress"] = stress(test, dev)
    ensure(data["stress"] == read(test/"stress_counts.json"), "Stress score mismatch")
    meta, packets, check = signals(test)
    ensure(packets == read(test/"matched_index.json"), "Packet drift")
    result = report(meta, packets)
    result["checks"] = check
    matched = read(test/"matched_counts.json")
    ensure(result == {k: v for k, v in matched.items() if k != "simulation"}, "Matched report drift")
    data.update(matched=matched, posthoc=diagnostics(meta, packets))
    data["inventory"] = replay(test, test/"inventory.sqlite")
    ensure(data["inventory"] == read(test/"guard_counts.json"), "Deletion replay drift")
    data["audit"] = dict(dev=prove(dev, dev/"verified.sqlite", "calibrated_index.json", recordings),
                         test=prove(test, test/"verified.sqlite", "calibrated_index.json", recordings),
                         with_distractors=prove(test, test/"matched.sqlite", "matched_index.json", recordings))
    return data


def encode(obj, indent=0):
    compact = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)
    if not isinstance(obj, dict) or len(compact) <= 310:
        return compact
    prefix = " "*(indent+2)
    return "{\n"+",\n".join(prefix+json.dumps(k, ensure_ascii=False)+": "+encode(obj[k], indent+2)
                             for k in sorted(obj))+"\n"+" "*indent+"}"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "test", "previous", "recordings", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    stats = aggregate(args.development, args.test, args.previous, args.recordings)
    args.output.write_bytes((encode(stats)+"\n").encode("utf8"))
    print(stats["audit"])
