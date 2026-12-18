"""Use a fixed, role-balanced bank from other operators to remove prompt-specific offsets."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evidence_glm import sha, write
from procedure_audit import ensure
from wheel_baselines import names_by_clip
from wheel_glm import PRIMARY
from wheel_review import index, init_tickets, recommend, decision, PARTS
from wheel_score import metrics, read
from review_store import ReviewStore

MODES = PRIMARY + ("direct",)


def glm_rows(folder, meta):
    ensure(read(folder/"outputs"/"engine.json")["archive"] == sha((folder/"views.zip").read_bytes()),
           "Wrong input archive")
    out = defaultdict(dict)
    for t in meta:
        q = read(folder/"outputs"/(t + ".json"))
        ensure(q["complete"] and q["views"] == meta[t]["views"], "Mismatched record")
        for mode in MODES:
            rows = q["results"][mode]
            ensure(len(rows) == 2 and all(r["visual"] == 432 for r in rows), "Inconsistent budget")
            out[mode][t] = [x["margin"] for x in rows]
    return dict(out)


def adjust(bank, train_values, queries, raw):
    offsets = {}
    corrected = {}
    for tag, v in queries.items():
        person = v["person"]
        if person not in offsets:
            ids = [t for t, x in bank.items() if x["split"] == "train" and x["person"] != person]
            ensure(ids and len(ids) % 2 == 0, "Empty or unpaired reference")
            groups = names_by_clip({k: bank[k] for k in ids})
            ensure(all(len(pair) == 2 and {bank[t]["side"] for t in pair} == set(PARTS)
                       for pair in groups.values()), "Unbalanced reference")
            subset = [train_values[k] for k in sorted(ids)]
            ensure(all(len(y) == len(raw[tag]) for y in subset), "Wrong dimension")
            offsets[person] = [mean(y) for y in zip(*subset)]
        corrected[tag] = [a-b for a, b in zip(raw[tag], offsets[person], strict=True)]
    return corrected, offsets


def shift_counts(meta, before, after):
    def verdict(values):
        return {k: (v > 0 if meta[k]["side"] == "front" else v < 0) for k, v in values.items()}
    a, b = verdict(before), verdict(after)
    diff = {k: int(b[k])-int(a[k]) for k in meta}
    grouped = {}
    for name in ("clip", "person"):
        total = Counter()
        for k, change in diff.items():
            total[meta[k][name]] += change
        grouped[name] = dict(better=sum(v > 0 for v in total.values()), tied=sum(v == 0 for v in total.values()),
                             worse=sum(v < 0 for v in total.values()))
    return dict(fixed=sum(v == 1 for v in diff.values()), broken=sum(v == -1 for v in diff.values()),
                grouped=grouped)


def summary(meta, rows, new):
    a = {k: mean(rows[k]) for k in meta}
    b = {k: mean(new[k]) for k in meta}
    old, old_rank = metrics(meta, a)
    corrected, new_rank = metrics(meta, b)
    ensure(old_rank == new_rank and old["ties"] == corrected["ties"], "A constant must preserve ranking")
    def agree(data):
        return sum(min(data[k]) > 0 or max(data[k]) < 0 for k in meta)
    def breakdown(vec):
        return dict(front_hits=sum(r["side"] == "front" and vec[t] > 0 for t, r in meta.items()),
                    rear_hits=sum(r["side"] == "rear" and vec[t] < 0 for t, r in meta.items()))
    return dict(hits=old["hits"], raw=old["single_hits"], adjusted=corrected["single_hits"],
                raw_both=old["both_independent"], adjusted_both=corrected["both_independent"],
                agreeing_before=agree(rows), agreeing_after=agree(new),
                side_before=breakdown(a), side_after=breakdown(b),
                changes=shift_counts(meta, a, b))


def assess(meta, signals):
    totals = {}
    rank = sorted(signals, key=lambda t: (-abs(signals[t]["clip"]), t))
    for method in ("raw_joint", "adjusted_joint", "two_clip", "clip", "raw_glm", "adjusted_glm", "local_zero"):
        def accept(s, side):
            v = signals[s]
            opts = {"raw_joint": [v["clip"], *v["raw"]],
                    "adjusted_joint": [v["clip"], *v["glm"]],
                    "two_clip": [v["clip"], v["local_zero"]], "clip": [v["clip"]],
                    "raw_glm": [mean(v["raw"])], "adjusted_glm": [mean(v["glm"])],
                    "local_zero": [v["local_zero"]]}
            return min(opts[method]) > 0 if side == "front" else max(opts[method]) < 0
        sent = sum(accept(k, s) for k in meta for s in PARTS)
        true = sum(accept(k, meta[k]["side"]) for k in meta)
        same = sum((signals[k]["clip"] > 0 if meta[k]["side"] == "front" else signals[k]["clip"] < 0)
                   for k in rank[:sent])
        complete = Counter(ok=0, wrong=0, abstained=0)
        for ids in names_by_clip(meta).values():
            for side in PARTS:
                matches = [k for k in ids if accept(k, side)]
                if method == "adjusted_joint":
                    result = decision([signals[k] for k in ids], side, "open")
                    ensure((result["candidate"] if result else None) == (matches[0] if len(matches) == 1 else None),
                           "Policy mismatch")
                complete["abstained" if len(matches) != 1 else
                         ("ok" if meta[matches[0]]["side"] == side else "wrong")] += 1
        totals[method] = dict(n=len(meta), found=true, wrong_if_target_missing=sent-true, reviewed=sent,
                              clip_same_count_correct=same, both_candidates=dict(complete))
    return totals


def load_packets(folder, development):
    base = read(development/"key.json")
    meta = read(folder/"key.json")
    if development.resolve() != folder.resolve():
        ensure(not ({x["person"] for x in base.values()} & {x["person"] for x in meta.values()}),
               "Shared person across cohorts")
        ensure(all(v["split"] == "test" for v in meta.values()), "Unrecognized check split")
        for k in ("template", "config", "model", "torch", "transformers", "attention"):
            ensure(read(folder/"outputs"/"engine.json")[k] == read(development/"outputs"/"engine.json")[k],
                   "Changed model conditions")
        ensure(read(folder/"clip.json")["weight_hash"] == read(development/"clip.json")["weight_hash"],
               "CLIP weights changed")
    train = glm_rows(development, base)
    raw = glm_rows(folder, meta)
    train["clip_zero"] = {k: [v] for k, v in read(development/"clip.json")["scores"]["hand"]["zero"].items()}
    raw["clip_zero"] = {k: [v] for k, v in read(folder/"clip.json")["scores"]["hand"]["zero"].items() if k in meta}
    offsets, updated = {}, {}
    for mode in raw:
        updated[mode], offsets[mode] = adjust(base, train[mode], meta, raw[mode])
    bank = index(folder, meta)
    for t, packet in bank.items():
        packet["raw"] = packet["glm"]
        packet["glm"] = updated["hand"][t]
        packet["local_zero"] = updated["clip_zero"][t][0]
        packet["offset"] = offsets["hand"][meta[t]["person"]]
    return meta, raw, updated, bank, offsets


def report(folder, development, other=None):
    meta, raw, new, packets, offsets = load_packets(folder, development)
    def one(pool):
        ids = {k: packets[k] for k in pool}
        return dict(n=len(pool), people=len({v["person"] for v in pool.values()}),
                    calibration={k: summary(pool, raw[k], new[k]) for k in raw},
                    policy=assess(pool, ids))
    write(folder/"calibrated_index.json", packets)
    write(folder/"offsets.json", offsets)
    results = dict(all=one(meta))
    if folder.resolve() == development.resolve():
        results["validation"] = one({t: v for t, v in meta.items() if v["split"] == "val"})
    else:
        results["fixed_offsets"] = {k: next(iter(v.values())) for k, v in offsets.items()}
        if other:
            seen = {v["clip"] for v in read(other).values()}
            reduced = {t: v for t, v in meta.items() if v["clip"] not in seen}
            results["outside_previous_repair"] = one(reduced)
    return results


def simulate(folder, path, *, matched=False, policy="open"):
    if path.exists():
        raise FileExistsError(path)
    packets = read(folder/("matched_index.json" if matched else "calibrated_index.json"))
    store = ReviewStore(path)
    try:
        init_tickets(store, packets)
        actions = Counter()
        for asset in sorted({e["asset"] for e in packets.values()}):
            for part in PARTS:
                item = recommend(store, packets, asset, part, policy)
                item["reader"] = "matched" if matched else "train_mean_adjusted"
                store.propose("assistant", item["ticket"], item)
                actions[item["action"]] += 1
        actions["closed"] = store.db.execute("SELECT COUNT(*) FROM ticket WHERE status='closed'").fetchone()[0]
        actions["observations"] = store.db.execute("SELECT COUNT(*) FROM observation").fetchone()[0]
        return dict(actions)
    finally:
        store.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "development", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--database", type=Path)
    args = cli.parse_args()
    result = report(args.folder, args.development, args.previous)
    if args.database:
        result["simulation"] = simulate(args.folder, args.database)
    write(args.dest, result)
