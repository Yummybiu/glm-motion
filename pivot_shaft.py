"""Post-hoc geometric diagnosis. Uses extra mark information, never feeds a cache selector."""
import argparse
from pathlib import Path
import numpy as np
from contact_track import read, require, save
from pivot_score import FRONT, ORDER, bundle, grade, totals, noisy
from rail_inputs import signed


def adjusted(m, pair, method):
    if not pair:
        return m["point"] if method not in ("only", "strict") else None
    if method == "strict" and pair["grade"] < 2:
        return None
    if method in ("p", "q"):
        return pair[method]
    if method == "high" and pair["grade"] < 2:
        return m["point"]
    return np.mean([pair["p"], pair["q"]], axis=0).tolist()


def common_middle(mid, pairs):
    """Condition on visibility, never correctness. No fallback, same axis and same frames."""
    methods = ("initial", "p", "q", "both")
    result = {}
    for name, firm in (("projectable", False), ("firm", True)):
        counts = {m: dict(correct=0, front=0, rear=0, joint=0, four=0) for m in methods}
        n = front = complete = 0
        for frames in mid:
            require(len(frames) == len(FRONT))
            values = {m: [] for m in methods}
            for frame, is_front in zip(frames, FRONT):
                mark = frame["mark"]
                ends = pairs.get(frame["sha"])
                if not ends or (firm and ends["grade"] != 2):
                    continue
                if mark["axis"] is None or mark["point"] is None:
                    continue
                n += 1
                front += int(is_front)
                for m in methods:
                    point = mark["point"] if m == "initial" else adjusted(mark, ends, m)
                    value = signed(point, mark["axis"])
                    values[m].append(value)
                    if value != 0 and (value > 0) == is_front:
                        counts[m]["correct"] += 1
                        counts[m]["front" if is_front else "rear"] += 1
            if len(values["initial"]) == len(FRONT):
                complete += 1
                for m in methods:
                    g = grade(values[m])
                    for metric in ("joint", "four"):
                        counts[m][metric] += g[metric]
        result[name] = dict(views=n, front=front, rear=n-front, complete=complete, methods=counts)
    return result


def report(data, pairs):
    selected = {z["seg"][s][t]["sha"] for z in data.values() for s in ORDER for t in z["picks"][s].values()}
    known = {f["sha"] for z in data.values() for frames in z["seg"].values() for f in frames.values()}
    require(set(pairs) <= known)
    # A run without external forecasts may select a strict subset of marked frames.
    pairs = {h: r for h, r in pairs.items() if h in selected}
    for r in pairs.values():
        require(r["grade"] in (1, 2))
        for p in ("p", "q"):
            x, y = r[p]
            require(0 <= x < 560 and 0 <= y < 315)
    methods = ["p", "q", "high", "only", "strict", "both"]
    rows, mid, details = {}, [], {}
    for k, z in data.items():
        scores = {}
        for policy in z["picks"]["17"]:
            info = scores[policy] = {}
            fs = [z["seg"][s][z["picks"][s][policy]] for s in ORDER]
            for mode in methods:
                ms = [dict(f["mark"], point=adjusted(f["mark"], pairs.get(f["sha"]), mode)) for f in fs]
                values = [signed(m["point"], m["axis"]) for m in ms]
                summary = grade(values)
                summary.update(linked=sum(f["sha"] in pairs for f in fs),
                               firm=sum(pairs.get(f["sha"], {}).get("grade") == 2 for f in fs))
                rows.setdefault(mode, {}).setdefault(policy, {})[k] = summary
                info[mode] = dict(values=values, **summary)
                if mode == "both" and policy == "middle":
                    mid.append(ms)
        details[k] = scores
    groups = dict(all=list(data), fresh=[k for k, z in data.items() if z["fresh"]],
                  within15=[k for k, z in data.items() if z["gap"] <= 15],
                  same=[k for k, z in data.items() if z["events"]["17"]["mid"] < z["events"]["20"]["mid"]],
                  reverse=[k for k, z in data.items() if z["events"]["17"]["mid"] > z["events"]["20"]["mid"]],
                  new_person=[k for k, z in data.items() if z["person_new"]])
    agg = {}
    for g, keys in groups.items():
        agg[g] = dict(n=len(keys))
        for mode in methods if g == "all" else ["both"]:
            agg[g][mode] = {p: totals([r[k] for k in keys]) for p, r in rows[mode].items()
                            if mode == "both" or p == "middle"}
    paired = {}
    base = rows["both"]["quality"]
    for p, record in rows["both"].items():
        delta = [r["joint"]-base[k]["joint"] for k, r in record.items()]
        paired[p] = dict(gained=delta.count(1), lost=delta.count(-1))
    noise, freq = noisy(mid)
    for k, n in zip(data, freq):
        details[k]["joint_jitter"] = n
    fixed = [[z["seg"][s][z["picks"][s]["middle"]] for s in ORDER] for z in data.values()]
    return dict(groups=agg, paired=paired, noise=noise, selected=len(selected), pairs=len(pairs),
                common_middle=common_middle(fixed, pairs)), details


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("labels", type=Path)
    args = cli.parse_args()
    agg, detail = report(bundle(args.root, args.labels, color=False), read(args.root/"all_ends.json"))
    save(args.root/"shaft.json", agg)
    save(args.root/"shaft_detail.json", detail)
