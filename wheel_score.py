"""Score grouped video retrieval, true standalone predictions, and intervention effects."""
import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np

from evidence_glm import sha, write
from procedure_audit import ensure
from wheel_baselines import names_by_clip
from wheel_glm import PRIMARY, FREE, responses


def read(path):
    return json.loads(path.read_bytes())


def metrics(meta, values, allow_single=True):
    """Higher score indicates the plate end. No shared thresholds or tie rescue."""
    ensure(set(values) == set(meta) and all(isfinite(x) for x in values.values()), "Incomplete scores")
    stats = defaultdict(lambda: [0, 0])
    people = defaultdict(list)
    decisions = {}
    for clip, (a, b) in names_by_clip(meta).items():
        f, r = (a, b) if meta[a]["side"] == "front" else (b, a)
        ensure(meta[r]["side"] == "rear" and meta[f]["side"] == "front", "Bad pair")
        good = values[f] > values[r]
        decisions[clip] = bool(good)
        people[meta[f]["person"]].append(int(good))
        sub = [meta[f]["split"], "front_first" if meta[f]["slot"] == 0 else "rear_first"]
        for k in sub:
            stats[k][0] += int(good)
            stats[k][1] += 1
    ties = sum(values[u] == values[v] for u, v in names_by_clip(meta).values())
    out = dict(hits=sum(decisions.values()), n=len(decisions), ties=ties, breakdown=dict(stats),
               macro_person=round(mean(mean(v) for v in people.values()), 5))
    if allow_single:
        verdicts = {t: x > 0 if meta[t]["side"] == "front" else x < 0 for t, x in values.items()}
        out.update(single_hits=sum(verdicts.values()), single_n=len(values), front_calls=sum(v > 0 for v in values.values()),
                   rear_calls=sum(v < 0 for v in values.values()),
                   both_independent=sum(verdicts[u] and verdicts[v] for u, v in names_by_clip(meta).values()))
    return out, decisions


def compare(a, b):
    ensure(a.keys() == b.keys(), "Unpaired")
    return dict(fixed=sum(a[k] and not b[k] for k in a), broken=sum(b[k] and not a[k] for k in a))


def pose_summary(meta):
    d = [f for v in meta.values() for f in v["frames"]]
    valid = [f for f in d if all(f[k] is not None for k in ("target", "hold", "linear"))]
    ensure(valid, "No valid points")
    out = dict(frames=len(d), missing=sum(r["target"] is None for r in d),
               both_hands=sum(all(h is not None for h in f["hands"]) for f in d),
               forecast_n=len(valid), hold_fallback=sum(r["hold"] is None for r in d))
    for name in ("hold", "linear"):
        e = [float(np.linalg.norm(np.asarray(x["target"]) - x[name])) for x in valid]
        out[name] = dict(mean_px=round(mean(e), 3), median_px=round(median(e), 3))
    return out


def scores(folder):
    meta = read(folder/"key.json")
    cv = read(folder/"cv.json")
    clip = read(folder/"clip.json")
    ensure((len(meta), len(names_by_clip(meta))) in ((60, 30), (38, 19)), "Incomplete pool")
    ensure(not ({r["person"] for r in meta.values() if r["split"] == "train"} &
                {r["person"] for r in meta.values() if r["split"] == "val"}), "Overlapping persons")
    grouped, marks = {}, {}
    def add(key, vec, independent=True):
        grouped[key], marks[key] = metrics(meta, {k: vec[k] for k in meta}, independent)

    add("chronology", {t: r["slot"] for t, r in meta.items()}, False)
    add("dark_count", cv["count"], False)
    for collection, name in [(cv, "cv"), (clip, "clip")]:
        for mode, variants in collection["scores"].items():
            for rule, vals in variants.items():
                add(f"{name}_{mode}_{rule}", vals, rule != "pair_nn")

    report = dict(people=len({x["person"] for x in meta.values()}), step_counts=dict(Counter(
        str(x["step"]) for x in meta.values())), hand=pose_summary(meta), detected=cv["frames_with_candidates"],
        methods=grouped)
    if not (folder/"outputs").exists():
        return report
    outputs = folder/"outputs"
    engine = read(outputs/"engine.json")
    ensure(engine["archive"] == sha((folder/"views.zip").read_bytes()), "Input changed")
    report["model"] = {k: engine[k] for k in ("model", "gpu", "torch", "transformers", "attention")}
    rows = {t: read(outputs/(t+".json")) for t in meta}
    keys = (*PRIMARY, "direct")
    for t, task in rows.items():
        ensure(task["complete"] and task["views"] == meta[t]["views"] and set(task["results"]) == set(keys),
               "Bad output")
    private = {}
    for mode in keys:
        method = "glm_"+mode
        values, orders = {}, [{}, {}]
        timing, allrows = [], []
        for tag, task in rows.items():
            runs = task["results"][mode]
            ensure(len(runs) == 2 and all(r["visual"] == 432 for r in runs), "Bad budget")
            allrows.extend(runs)
            values[tag] = (runs[0]["margin"]+runs[1]["margin"])/2
            for j in (0, 1):
                orders[j][tag] = runs[j]["margin"]
            timing.append(sum(r["seconds"] for r in runs))
        add(method, values)
        private[mode] = values
        group = grouped[method]
        ordered = [metrics(meta, o) for o in orders]
        group["order_pair_hits"] = [data["hits"] for data, _ in ordered]
        group["order_both_correct"] = sum(all(d[k] for _, d in ordered) for k in marks[method])
        group["sign_consistent"] = sum(orders[0][t]*orders[1][t] > 0 for t in meta)
        group["top_is_label"] = sum(r["top_is_label"] for r in allrows)
        group["median_s"] = round(median(timing), 3)
        group["peak_mib"] = round(max(r["peak_mib"] for r in allrows), 1)
        if mode in FREE:
            pairs = {k: [responses(x["raw"], ("宽", "梁")) for x in task["results"][mode]]
                     for k, task in rows.items()}
            stable = {k: int(x == y == "宽") - int(x == y == "梁") for k, (x, y) in pairs.items()}
            group["free"] = dict(valid=sum(z is not None for v in pairs.values() for z in v),
                                 counts=dict(Counter("/".join(x or "?" for x in p) for p in pairs.values())),
                                 stable=sum(v != 0 for v in stable.values()),
                                 correct=sum((v > 0 if meta[k]["side"] == "front" else v < 0)
                                             for k, v in stable.items()),
                                 agreement=sum(v*values[k] > 0 for k, v in stable.items()))
    report["hand_vs"] = {k: compare(marks["glm_hand"], v) for k, v in marks.items()}
    report["comparisons"] = {a+"_vs_"+b: compare(marks["glm_"+a], marks["glm_"+b])
                             for a, b in (("joint", "joint_center"), ("linear", "hold"), ("full", "direct"),
                                           ("full", "repeat"), ("hand", "linear"), ("full", "no_hand_region"))}
    write(folder/"pair_details.json", dict(ranks=marks, margins=private))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    write(args.dest, scores(args.folder))
