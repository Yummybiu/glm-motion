"""Offline visual suggestions for scoped work orders. No authority to certify a part."""
import argparse
from collections import Counter
import io
import json
from math import isfinite
from pathlib import Path
from statistics import median

from PIL import Image

from evidence_glm import sha, write
from procedure_audit import ensure
from review_store import ReviewStore
from wheel_baselines import names_by_clip
from wheel_score import read, metrics
from wheel_views import WIDTH, HEIGHT, BOX_W, BOX_H, OFFSETS, render

FRONT = "front"
REAR = "rear"
PARTS = (FRONT, REAR)
NAMES = {"前轮": FRONT, "前轮组件": FRONT, "后轮": REAR, "后轮组件": REAR,
         "front": FRONT, "rear": REAR}


def index(folder, key):
    """Projection after offline features are computed. Only score inputs and pointers survive."""
    clip = read(folder/"clip.json")["scores"]
    packets = {}
    for t, item in key.items():
        row = read(folder/"outputs"/(t+".json"))
        ensure(row["complete"] and item["views"] == row["views"], "Feature association mismatch")
        refs = [dict(frame=f["frame"], image_sha=f["sha"], bounds=f["bounds"]["hand"],
                     fallback=f["target"] is None, view_sha=h, full_sha=g)
                for f, h, g in zip(item["frames"], row["views"]["hand"], row["views"]["full"], strict=True)]
        packets[t] = dict(asset=item["clip"], candidate=t, frames=refs, clip=clip["full"]["prototype"][t],
                          local_zero=clip["hand"]["zero"][t],
                          glm=[x["margin"] for x in row["results"]["hand"]])
    return packets


def sign(target):
    if target not in PARTS:
        raise ValueError("unknown scope")
    return 1 if target == FRONT else -1


def decision(candidates, target, policy="agreement"):
    """A pair explicitly assumes exactly one of each. 'open' has no such assumption."""
    s = sign(target)
    ensure(len(candidates) > 0 and len({x["asset"] for x in candidates}) == 1,
           "One asset with distinct windows required")
    ensure(len({r["candidate"] for r in candidates}) == len(candidates), "Duplicate window")
    ensure(all(len(c["glm"]) == 2 and all(isfinite(v) for v in (c["clip"], *c["glm"]))
               for c in candidates), "Invalid reader scores")
    if policy in ("open", "scoped", "clip_scoped", "local_clip", "rgb_only"):
        accepted = [c for c in candidates if s*c["clip"] > 0]
        if policy not in ("local_clip", "rgb_only"):
            accepted = [c for c in accepted if all(s*v > 0 for v in c["glm"])]
        if policy == "scoped":
            ensure(all(len(c.get("scope", [])) == 2 and all(isfinite(v) for v in c["scope"])
                       for c in candidates), "Missing action scores")
            accepted = [c for c in accepted if min(c["scope"]) > 0]
        if policy in ("clip_scoped", "local_clip"):
            ensure(all("clip_scope" in c and isfinite(c["clip_scope"]) for c in candidates),
                   "Missing CLIP scope scores")
            accepted = [c for c in accepted if c["clip_scope"] > 0]
        return accepted[0] if len(accepted) == 1 else None
    ensure(len(candidates) == 2, "Forced comparison cannot handle missing candidates")
    a, b = candidates
    delta = [a["clip"] - b["clip"]]
    if policy == "agreement":
        delta += [u-v for u, v in zip(a["glm"], b["glm"])]
    elif policy == "two_clip":
        delta.append(a["local_zero"] - b["local_zero"])
    elif policy != "clip":
        raise ValueError("Unknown policy")
    if all(s*v > 0 for v in delta):
        return a
    if all(s*v < 0 for v in delta):
        return b
    return None


def gate_stats(meta, packets):
    groups = list(names_by_clip(meta).values())
    result = {}
    for policy in ("clip", "agreement", "two_clip"):
        per_clip = []
        votes = []
        for u, v in groups:
            a, b = packets[u], packets[v]
            choice = decision([a, b], FRONT, policy)
            accepted = choice is not None
            good = accepted and meta[choice["candidate"]]["side"] == FRONT
            ensure(decision([b, a], FRONT, policy) == choice, "Slot sensitivity")
            per_clip.append((abs(a["clip"] - b["clip"]), min(u, v),
                             meta[u if a["clip"] > b["clip"] else v]["side"] == FRONT and a["clip"] != b["clip"]))
            votes.append((meta[u]["split"], accepted, good))
        def summary(ballots):
            used = sum(int(ok) for _, ok, _ in ballots)
            hits = sum(int(x) for _, _, x in ballots)
            return dict(n=len(ballots), sent=used, correct=hits, wrong=used-hits, withheld=len(ballots)-used)
        item = summary(votes)
        item["val"] = summary([r for r in votes if r[0] == "val"])
        same_count = sorted(per_clip, key=lambda x: (-x[0], x[1]))[:item["sent"]]
        item["clip_at_equal_count_correct"] = sum(int(r[-1]) for r in same_count)
        result[policy] = item
    per_item = {}
    for name in ("agree_sign", "clip_sign", "glm_sign", "always"):
        tally = Counter(present=0, false_suggestion=0)
        for u, v in groups:
            pair = [packets[u], packets[v]]
            for part in PARTS:
                s = sign(part)
                if name == "always":
                    tally.update(present=1, false_suggestion=1)
                    continue
                selected = []
                for p in pair:
                    belongs = part == meta[p["candidate"]]["side"]
                    if name == "agree_sign":
                        yes = decision([p], part, "open") is not None
                    elif name == "clip_sign":
                        yes = s*p["clip"] > 0
                    else:
                        yes = s*sum(p["glm"]) > 0
                    if yes:
                        tally["present" if belongs else "false_suggestion"] += 1
                        selected.append(belongs)
                if len(selected) == 1:
                    tally["pair_correct" if selected[0] else "pair_wrong"] += 1
                else:
                    tally["pair_withheld"] += 1
        per_item[name] = dict(n_requested=2*len(groups), **dict(tally))
    result["single_candidate"] = per_item

    def normalized(fn):
        val = {k: fn(v) for k, v in packets.items()}
        scale = median(abs(val[u] - val[v]) for u, v in groups) or 1.
        return {k: x/scale for k, x in val.items()}
    x, y = normalized(lambda v: v["clip"]), normalized(lambda v: sum(v["glm"])/2)
    result["exploratory_sum"] = metrics(meta, {k: x[k]+y[k] for k in x}, False)[0]
    return result


def init_tickets(store, packets):
    """Simulated offline requests, including table setup. No ground truth or fabricated approvals."""
    assets = {}
    for p in packets.values():
        name = p["asset"]
        assets[name] = max(assets.get(name, 0), max(r["frame"] for r in p["frames"]))
    with store.db as db:
        db.execute("INSERT INTO staff VALUES('assistant','agent')")
        for name, end in assets.items():
            db.execute("INSERT INTO asset VALUES(?,?)", (name, end))
            for target in PARTS:
                tid, pid = f"{name}:{target}", f"{name}/{target}"
                db.execute("INSERT INTO part VALUES(?,?,?)", (pid, name, target+"_wheel_assembly"))
                db.execute("INSERT INTO ticket VALUES(?,?,?,'open',1)", (tid, name, end))
                db.execute("INSERT INTO scope VALUES(?,?,?)", (tid, pid, name))


def recommend(store, packets, asset, target, rule="open"):
    """Queries never write approvals. A returned crop is a lead to inspect, even at high scores."""
    sign(target)
    ticket = f"{asset}:{target}"
    context = store.explain(ticket)
    ensure(context["asset"] == asset and len(context["parts"]) == 1 and
           context["parts"][0]["part"] == f"{asset}/{target}", "Inconsistent scope")
    candidates = sorted((p for p in packets.values() if p["asset"] == asset), key=lambda p: p["candidate"])
    selection = decision(candidates, target, rule)
    return dict(ticket=ticket, requested_part=target, policy=rule, verified=False,
                action="inspect" if selection else "manual_review",
                evidence=selection, candidate_ids=[v["candidate"] for v in candidates])


def replay(folder, dest):
    if dest.exists():
        raise FileExistsError(dest)
    key = read(folder/"key.json")
    packets = index(folder, key)
    write(folder/"review_index.json", packets)
    report = gate_stats(key, packets)
    store = ReviewStore(dest)
    try:
        init_tickets(store, packets)
        for asset in sorted({x["asset"] for x in packets.values()}):
            for part in PARTS:
                proposal = recommend(store, packets, asset, part)
                store.propose("assistant", proposal["ticket"], proposal)
        report["db"] = dict(proposals=store.db.execute("SELECT count(*) FROM proposal").fetchone()[0],
                            closed=store.db.execute("SELECT count(*) FROM ticket WHERE status='closed'").fetchone()[0],
                            verified=store.db.execute("SELECT count(*) FROM observation WHERE verified=1").fetchone()[0])
    finally:
        store.close()
    return report


def verify_frames(packet, archives, recordings):
    """Reconstruct the exact input pixels. Matching pixels say nothing about the correct part."""
    import re
    from wheel_baselines import Streams
    name = packet["asset"]
    ensure(re.fullmatch(r"[0-9]+_(?:assy|main)_[0-9]+_[0-9]+", name), "Unrecognized recording")
    sources = [p.parent for p in recordings.rglob("hands.csv") if p.parent.name == name]
    ensure(len(sources) == 1, "Expected one source folder")
    frames = packet["frames"]
    ensure(len(frames) == 3 and [f["frame"] for f in frames] ==
           [frames[0]["frame"]+d for d in OFFSETS], "Frame sequence mismatch")
    with Streams(archives) as z:
        for ref in frames:
            raw = (sources[0]/"rgb"/f"{ref['frame']:06d}.jpg").read_bytes()
            ensure(sha(raw) == ref["image_sha"], "Frame checksum failed")
            x, y, u, v = ref["bounds"]
            ensure(0 <= x < u <= WIDTH and 0 <= y < v <= HEIGHT and (u-x, v-y) == (BOX_W, BOX_H),
                   "Invalid crop")
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            ensure(image.size == (WIDTH, HEIGHT), "Unexpected input size")
            for mode, digest in (("hand", ref["view_sha"]), ("full", ref["full_sha"])):
                buf = z.read(digest+".png")
                ensure(sha(buf) == digest, "Input checksum failed")
                pixels = Image.open(io.BytesIO(buf)).convert("RGB")
                view = render(image, ref["bounds"], mode)
                ensure(view.size == pixels.size and view.tobytes() == pixels.tobytes(), "Pixel mismatch")
    return len(frames)


def query(folder, database, asset, name, rule, source="raw", recordings=None):
    ensure(name in NAMES, "Unsupported part")
    if not database.is_file():
        raise FileNotFoundError(database)
    filename = {"raw": "review_index.json", "adjusted": "calibrated_index.json", "matched": "matched_index.json"}
    packets = read(folder/filename[source])
    store = ReviewStore(database, readonly=True)
    try:
        result = recommend(store, packets, asset, NAMES[name], rule)
    finally:
        store.close()
    result["source"] = source
    if recordings:
        archives = [folder/("matched.zip" if source == "matched" else "views.zip")]
        result["checked_source_frames"] = sum(verify_frames(packets[t], archives, recordings)
                                              for t in result["candidate_ids"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("database", type=Path)
    cli.add_argument("--build", type=Path, help="Create the demo and write counts into this JSON")
    cli.add_argument("--asset")
    cli.add_argument("--part", choices=tuple(NAMES))
    cli.add_argument("--source", choices=("raw", "adjusted", "matched"), default="raw")
    cli.add_argument("--recordings", type=Path, help="Verify original frames and exact input pixels")
    cli.add_argument("--policy", choices=("agreement", "open", "two_clip", "clip", "scoped", "clip_scoped",
                                         "local_clip", "rgb_only"), default="open")
    a = cli.parse_args()
    if a.build:
        write(a.build, replay(a.folder, a.database))
    elif a.asset and a.part:
        result = query(a.folder, a.database, a.asset, a.part, a.policy, a.source, a.recordings)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        cli.error("Supply --build or --asset and --part")
