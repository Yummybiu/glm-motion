"""Grouped tests of action recognition, part choice and selective recommendations."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

from evidence_glm import sha, write
from wheel_baselines import names_by_clip
from wheel_calibrate import simulate
from wheel_review import PARTS, decision, sign
from wheel_stress import agree, action, read, require


def signals(out):
    meta = read(out/"matched_key.json")
    rgb = read(out/"matched_clip.json")
    known = read(out/"calibrated_index.json")
    offsets = read(out/"calibration.json")["fixed_offsets"]
    require(len(meta) == 57 and len(known) == 38 and set(meta) == set(rgb))
    engine = read(out/"matched_results"/"engine.json")
    ref = read(out/"stress_results"/"engine.json")
    require(engine["archive"] == sha((out/"matched.zip").read_bytes()))
    require(engine["triple"] == ref["runner"] and all(engine[k] == ref[k] for k in
            ("binary", "template", "config", "model", "torch", "transformers", "attention")))
    packets, times, deltas = {}, [], []
    for t, item in meta.items():
        r = read(out/"matched_results"/(t+".json"))
        require(r["images"] == item["views"]["hand"] and all(
                len(r[k]) == 2 and all(z["visual"] == 432 for z in r[k]) for k in ("binary", "multiple", "scope")))
        raw = [z["margin"] for z in r["binary"]]
        three = [z["scores"] for z in r["multiple"]]
        gate = [z["margin"] for z in r["scope"]]
        times.append(sum(z["seconds"] for z in r["scope"]))
        if t in known:
            p = known[t]
            old = read(out/"stress_results"/(t+".json"))
            require(p["asset"] == item["clip"] and raw == p["raw"] and
                    three == [z["scores"] for z in old["multiple"]])
            deltas.extend([abs(rgb[t]["rgb"]-p["clip"]),
                           abs(rgb[t]["local"]-offsets["clip_zero"][0]-p["local_zero"])])
        else:
            refs = [dict(f, view_sha=h, full_sha=g) for f, h, g in zip(
                item["frames"], item["views"]["hand"], item["views"]["full"], strict=True)]
            p = dict(clip=rgb[t]["rgb"], local_zero=rgb[t]["local"]-offsets["clip_zero"][0],
                     asset=item["clip"], frames=refs, candidate=t, raw=raw, offset=offsets["hand"],
                     glm=[a-b for a, b in zip(raw, offsets["hand"], strict=True)])
        packets[t] = dict(p, three=action(three), scope=gate, clip_scope=rgb[t]["clip_scope"], dark=rgb[t]["dark"])
    require(max(deltas) < 1e-4)
    return meta, packets, dict(repeated_binary_and_ternary=len(known), max_clip_delta=max(deltas),
                               median_scope_seconds=round(median(times), 4))


def questions(meta):
    groups = names_by_clip(meta)
    for ids in groups.values():
        require(len(ids) == 3 and {meta[t]["side"] for t in ids} == {"other", *PARTS})
        for side in PARTS:
            target = next(t for t in ids if meta[t]["side"] == side)
            other = next(t for t in ids if meta[t]["side"] == "other")
            yield ids, side, target, other


def select(candidates, side, policy):
    if policy in ("open", "scoped", "clip_scoped", "local_clip"):
        return decision(candidates, side, policy)
    if policy == "clip":
        return decision(candidates, side, "rgb_only")
    def fits(p):
        if policy == "three":
            return p["three"] == side
        if policy == "structure":
            return agree(p["glm"]) == side
        if policy == "two_clip":
            return agree([p["clip"], p["local_zero"]]) == side
        if policy == "scope_clip":
            return min(p["scope"]) > 0 and sign(side)*p["clip"] > 0
        raise ValueError("Unknown rule")
    accepted = [p for p in candidates if fits(p)]
    return accepted[0] if len(accepted) == 1 else None


def rankings(meta, packets):
    rows = []
    for ids, side, target, other in questions(meta):
        scores = sorted(((sign(side)*packets[t]["clip"], t) for t in ids), key=lambda p: (-p[0], p[1]))
        one, two = scores[:2]
        rows.append(dict(key=(one[1], side), score=one[0], gap=one[0]-two[0], hit=one[1] == target))
    return {k: [r["hit"] for r in sorted(rows, key=lambda x: (-x[k], x["key"]))] for k in ("score", "gap")}


def report(meta, packets):
    require(set(meta) == set(packets))
    ranks = rankings(meta, packets)
    results = {}
    for mode in ("clip", "two_clip", "structure", "open", "three", "scoped", "clip_scoped",
                 "scope_clip", "local_clip"):
        accepted = Counter(wheel=0, right=0, other=0)
        for k, r in meta.items():
            calls = [s for s in PARTS if select([packets[k]], s, mode)]
            require(len(calls) <= 1)
            if calls:
                accepted["other" if r["side"] == "other" else "wheel"] += 1
                accepted["right"] += int(calls[0] == r["side"])
        full = Counter(ok=0, wrong_other=0, wrong_end=0, abstained=0)
        missing = Counter(wrong_other=0, wrong_end=0, abstained=0)
        for ids, side, target, other in questions(meta):
            for pool, counter in ((ids, full), ([k for k in ids if k != target], missing)):
                choice = select([packets[t] for t in pool], side, mode)
                require(choice == select([packets[t] for t in reversed(pool)], side, mode))
                if not choice:
                    counter["abstained"] += 1
                else:
                    t = choice["candidate"]
                    counter["ok" if t == target else ("wrong_other" if t == other else "wrong_end")] += 1
        n = sum(full.values())-full["abstained"]
        results[mode] = dict(standalone=dict(accepted), full=dict(full), missing=dict(missing), sent=n,
                             clip_at_equal_count={k: sum(v[:n]) for k, v in ranks.items()})
    scope = {}
    for name, feature in (("glm", lambda p: mean(p["scope"])), ("clip", lambda p: p["clip_scope"]),
                          ("dark", lambda p: p["dark"])):
        vals = {k: feature(p) for k, p in packets.items()}
        diff = [vals[t]-vals[o] for _, _, t, o in questions(meta)]
        gate = lambda k: (min(packets[k]["scope"]) > 0 if name == "glm" else vals[k] > 0)
        scope[name] = dict(higher=sum(x > 0 for x in diff), ties=sum(x == 0 for x in diff),
                           both_higher=sum(a > 0 and b > 0 for a, b in zip(diff[::2], diff[1::2])))
        if name != "dark":
            scope[name].update(wheel=sum(gate(k) for k in meta if meta[k]["side"] != "other"),
                               other=sum(gate(k) for k in meta if meta[k]["side"] == "other"))
    return dict(queries=len(ranks["gap"]), policies=results, scope=scope)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--database", type=Path)
    args = cli.parse_args()
    meta, packets, checks = signals(args.folder)
    result = report(meta, packets)
    result["checks"] = checks
    write(args.folder/"matched_index.json", packets)
    if args.database:
        result["simulation"] = simulate(args.folder, args.database, matched=True, policy="open")
        require(result["simulation"].get("inspect", 0) == result["policies"]["open"]["sent"])
    write(args.folder/"matched_counts.json", result)
