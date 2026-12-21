"""Audit the anonymous inputs and output caches, then publish counts only."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import zipfile

import numpy as np
from contact_track import read, require, save
from evidence_glm import sha
from rail_pairs import tasks, select
from rail_inputs import signed, hand_rows, MODES
from rail_cv import decide, read_inputs, project, gallery
from rail_gallery import support
from rail_metrics import auc, calibrated, margin, paired, rank_pairs, summaries, stats


def digest(name):
    return sha(Path(__file__).with_name(name).read_bytes())


def records(root, folder, archive, jobs, group=False):
    checks = dict(script=digest("rail_match.py" if group else "rail_glm.py"),
                  engine=digest("evidence_glm.py"), archive=archive)
    if group:
        checks.update(ab=digest("rail_glm.py"), gallery=digest("rail_gallery.py"))
    files = sorted((root/folder).glob("*.json"))
    require({p.stem for p in files} == set(jobs))
    out, calls, models = {}, [], set()
    for p in files:
        row = read(p)
        h = row["id"]
        require(h == p.stem and all(row["meta"][k] == v for k, v in checks.items()))
        require(h == sha(json.dumps(jobs[h], sort_keys=True).encode()))
        require(set(row["out"]) == set(jobs[h]))
        require(all(row["meta"][k] == row["model"][k] for k in ["config", "template"]))
        models.add(tuple(row["model"][k] for k in ("model", "gpu", "torch", "transformers", "config", "template")))
        for scores in row["out"].values():
            require(math.isfinite(margin(scores)))
            calls += scores
        out[h] = row["out"]
    require(len(models) == 1)
    name, gpu, torch, trans, config, template = models.pop()
    require(name == "GLM-4.6V-Flash")
    perf = dict(model=name, gpu=gpu, torch=torch, transformers=trans, calls=len(calls),
                letters=sum(int(v["top_ab"]) for v in calls), positive=sum(v["ab"] > 0 for v in calls),
                peak_mib=round(max(v["peak_mib"] for v in calls), 2), seconds=round(sum(v["seconds"] for v in calls), 2),
                median_ms=round(1000*median(v["seconds"] for v in calls)), grids=sorted({v["visual"] for v in calls}))
    return out, perf


def camera_point(axis, hands):
    """Substitute HoloLens pinch centre for manual P, but keep the same structural reference."""
    pts = [np.asarray(q, float) for q in hands if q is not None]
    if not axis or not pts:
        return None
    b = np.array(axis["b"], float)
    mid = b+1.5*(b-axis["a"])/axis["pitch"]
    return min(pts, key=lambda q: np.linalg.norm(q-mid)).tolist()


def robust_sign(point, axis, radius):
    """Worst displacement of P along the axis in pixels. A and B remain fixed."""
    m = signed(point, axis)
    if m is None:
        return None
    step = np.linalg.norm(np.subtract(axis["a"], axis["b"]))/axis["pitch"]
    # signed() is rounded to four decimals. Reject the rounding band too.
    return decide(m) if (abs(m)-.00005)*step > radius else None


def missing_control(events, jobs, n, projected):
    """Only labelled external support can determine the missingness majority. A tie abstains."""
    answer = []
    for e, estimate in zip(events, projected):
        pool = gallery(events, e, n)
        counts = [sum(jobs[h]["scalar"]["distance"] is None for h in pool[label]) for label in (5, 6)]
        answer.append(estimate or decide(counts[0]-counts[1]))
    return answer


def probe(root, key, jobs, y, glm, n):
    guide = read(root/"probe_key.json")
    require(guide["parent"] == key["archive"] and sha((root/"probe.zip").read_bytes()) == guide["archive"])
    with zipfile.ZipFile(root/"probe.zip") as z:
        rows = json.loads(z.read("jobs.json"))
    data, perf = records(root, "probe_out", guide["archive"], rows)
    ids = {e["job"]: i for i, e in enumerate(key["events"])}
    require(set(rows) == set(guide["guide"]))
    swap = [None]*len(y)
    panel = {m: dict(n=0, both=0, changed=0, direction=0, identical=0) for m in ["scene", "bare"]}
    for k, pack in rows.items():
        ref = guide["guide"][k]
        q, donor = ref["original"], ref["donor"]
        require(ids[q] ^ 2 == ids[donor])
        require(pack["swap"]["path"] == jobs[donor]["path"]["path"])
        require(pack["swap"]["images"] == jobs[q]["axis"]["images"]+[jobs[donor]["path"]["images"][1]])
        swap[ids[q]] = decide(margin(data[k]["swap"]))
        if "bare0" not in pack:
            continue
        for name, row in panel.items():
            tags = [name+str(i) for i in (0, 1)]
            g = [signed(pack[t]["point"], pack[t]["axis"]) for t in tags]
            require(g[0]*g[1] < 0)
            s = [margin(data[k][t]) for t in tags]
            row["n"] += 1
            row["both"] += int(all(a*b > 0 for a, b in zip(s, g)))
            row["changed"] += int(s[0]*s[1] < 0)
            row["direction"] += int((s[0]-s[1])*(g[0]-g[1]) > 0)
            row["identical"] += int(s[0] == s[1])
    require({v["original"] for v in guide["guide"].values()} == set(e["job"] for e in key["events"][:4*n]))
    panel["swap_changes"] = sum(a != b for a, b in zip(swap[:4*n], glm[:4*n]))
    return swap, panel, perf


def gallery_predictions(root, key, n):
    index = read(root/"gallery_key.json")
    require(index["parent"] == key["archive"] and sha((root/"gallery.zip").read_bytes()) == index["archive"])
    with zipfile.ZipFile(root/"gallery.zip") as z:
        jobs = json.loads(z.read("jobs.json"))
    out, perf = records(root, "comparison", index["archive"], jobs, True)
    cv = read(root/"gallery_cv.json")
    require(cv["archive"] == index["archive"] and cv["script"] == digest("rail_gallery.py"))
    require(cv["model"] == read(root/"control.json")["model"])
    refs = index["refs"]
    require(set(jobs) == set(cv["out"]) == {r["key"] for r in refs.values()})
    result = {}
    for e in key["events"]:
        r = refs[e["job"]]
        k = r["key"]
        for name in jobs[k]:
            require(r[name]["members"] == support(key["events"], n, e))
            sign = 1 if r[name]["first"] else -1
            for label, val in [("g", margin(out[k][name])), ("c", cv["out"][k][name])]:
                result.setdefault("match_"+label+"_"+name, []).append(decide(val*sign))
    return result, perf


def color_control(root, key, jobs, y, n):
    index = read(root/"color_key.json")
    require(index["parent"] == key["archive"] and sha((root/"color.zip").read_bytes()) == index["archive"])
    with zipfile.ZipFile(root/"color.zip") as z:
        packs = json.loads(z.read("jobs.json"))
    out, perf = records(root, "color", index["archive"], packs)
    query = {v: k for k, v in index["guide"].items()}
    events = key["events"][:4*n]
    require(set(query) == {e["job"] for e in events} and set(query.values()) == set(packs))
    truth = y[:4*n]
    guesses, distances = {}, []
    for e in events:
        h = e["job"]
        a = packs[query[h]]["axis"]
        b = packs[query[h]]["path"]
        require(jobs[h]["axis"]["axis"] == a["axis"] == b["axis"] and a["point"] == b["point"])
        require(jobs[h]["path"]["path"] == b["path"])
        human = jobs[h]["point"]["point"]
        if a["point"] and human:
            distances.append(float(np.linalg.norm(np.subtract(a["point"], human))))
    for mode in ("axis", "path"):
        rows = [packs[query[e["job"]]][mode] for e in events]
        guesses["color_geo_"+mode] = [decide(signed(v["point"], v["axis"], v.get("path"))) for v in rows]
        s = [margin(out[query[e["job"]]][mode]) for e in events]
        guesses["color_glm_"+mode] = list(map(decide, s))
        guesses["color_centre_"+mode] = calibrated(events, s, n)
    real = s
    neg = read(root/"negative_key.json")
    require(neg["parent"] == key["archive"] and sha((root/"negative.zip").read_bytes()) == neg["archive"])
    with zipfile.ZipFile(root/"negative.zip") as z:
        negpack = json.loads(z.read("jobs.json"))
    negout, negperf = records(root, "negative", neg["archive"], negpack)
    lookup = {v: k for k, v in neg["guide"].items()}
    require(set(lookup) == set(query))
    for mode in ("shuffle", "swap"):
        items = []
        for i, e in enumerate(events):
            h = e["job"]
            m = negpack[lookup[h]][mode]
            o = packs[query[h]]["path"]
            donor = jobs[events[i ^ 2]["job"]]["path"] if mode == "swap" else jobs[h]["shuffle"]
            require(m["point"] == o["point"] and m["axis"] == o["axis"] and m["path"] == donor["path"])
            require(m["images"] == [o["images"][0], donor["images"][1]])
            items.append(m)
        estimates = [margin(negout[lookup[e["job"]]][mode]) for e in events]
        guesses["color_geo_"+mode] = [decide(signed(v["point"], v["axis"], v["path"])) for v in items]
        guesses["color_glm_"+mode] = list(map(decide, estimates))
        guesses["color_centre_"+mode] = calibrated(events, estimates, n)
        guesses["color_fixed_"+mode] = calibrated(events, estimates, n, reference=real)
    require(len(guesses["color_geo_axis"]) == len(truth))
    return guesses, perf, negperf, dict(overlap=len(distances), median_px=round(median(distances), 3) if distances else None)


def audit(labels, root, early):
    key, plan, jobs = read_inputs(root)
    require(early == key.get("earlier", False) and select(labels) == plan)
    events = key["events"]
    n = len(plan["blocks"])
    end = 4*n
    rows = tasks(plan)[:len(events)//2]
    repeat = 0 if early else len(plan["repeats"])
    require(len(events) == (end if early else len(tasks(plan))*2))
    y = [e["target"] for e in events]
    require(y[:end] == [5, 6, 6, 5]*n)
    cv = read(root/"control.json")
    require(cv["script"] == digest("rail_cv.py") and cv["archive"] == key["archive"])
    controls = cv["out"]
    ordered = [e["job"] for e in events]
    require(set(ordered) == set(controls))
    for i, e in enumerate(events):
        r = rows[i//2]
        require(e["pair"] == i//2 and e["end"] == i % 2 and e["person"] == r["person"])
        require(y[i] == int(r["order"][i % 2]))
        t = r["times"][i % 2]-(6 if early else 0)
        require(sha((labels/r["name"]/"rgb"/f"{t:06d}.jpg").read_bytes()) == e["source"])
        h = e["job"]
        require(project(jobs[h]) == controls[h]["geo"])
        if i % 2:
            require(jobs[h]["path"]["path"] == jobs[ordered[i-1]]["path"]["path"][::-1])
    records_glm, perf = records(root, "records", key["archive"], jobs)
    pred, rank, score, extra = {}, {}, {}, {}
    for m in MODES:
        s = [margin(records_glm[h][m]) for h in ordered]
        score[m] = s
        pred["glm_"+m] = [decide(v) for v in s]
        pred["centre_"+m] = calibrated(events, s, n)
        pred["force_"+m] = rank_pairs(s)
        rank[m] = dict(auc=round(auc(*[[x for x, t in zip(s[:end], y) if t == j] for j in (5, 6)]), 4),
                       minimum=min(s[:end]), maximum=max(s[:end]),
                       order_agree=sum(records_glm[h][m][0]["ab"]*records_glm[h][m][1]["ab"] < 0
                                       for h in ordered[:end]))
        if m != "scalar":
            pred["clip_"+m] = [decide(controls[h]["margin"][m]) for h in ordered]
    for m in ("axis", "path", "shuffle"):
        g = [decide(controls[h]["geo"][m]) for h in ordered]
        pred["geo_"+m] = g
        for policy in ["clip", "glm"]:
            pred["back_"+policy+"_"+m] = [a or b for a, b in zip(g, pred[policy+"_"+m])]
    pred["pinch"] = []
    for r in rows:
        hands, _ = hand_rows(labels/r["name"]/"hands.csv", [t-(6 if early else 0) for t in r["times"]])
        for hand in hands:
            axis = jobs[ordered[len(pred["pinch"])]]["axis"]["axis"]
            pred["pinch"].append(decide(signed(camera_point(axis, hand), axis)))
    available = [jobs[h]["scalar"]["distance"] is not None for h in ordered]
    for code in (5, 6):
        pred[f"has_{code}"] = [code if ok else 11-code for ok in available]
        pred[f"always_{code}"] = [code]*len(y)
        pred[f"order_{code}"] = [code, 11-code]*len(rows)
        pred[f"default_{code}"] = [v or code for v in pred["geo_axis"]]
    pred["default_support"] = missing_control(events, jobs, n, pred["geo_axis"])
    extra["sensitivity"] = {}
    for radius in [1, 2, 4, 8]:
        safe = [robust_sign(jobs[h]["axis"]["point"], jobs[h]["axis"]["axis"], radius) for h in ordered]
        extra["sensitivity"][str(radius)] = stats(safe, y, range(2*n))
    extra["same_as_scalar_centre"] = {
        name: sum(a == b for a, b in zip(values[:end], pred["centre_scalar"]))
        for name, values in pred.items() if name.startswith("default_")}
    if not early:
        pred["glm_swap"], extra["intervention"], extra["probe_run"] = probe(root, key, jobs, y, pred["glm_path"], n)
        gallery, extra["match_run"] = gallery_predictions(root, key, n)
        pred.update(gallery)
    color, extra["color_run"], extra["negative_run"], extra["auto_point"] = color_control(root, key, jobs, y, n)
    pred.update(color)
    complete = [i for i in range(2*n) if all(available[2*i:2*i+2])]
    whole = [i for i in range(n) if all(available[4*i:4*i+4])]
    strict = [2*i+j for i in whole for j in (0, 1)]
    tab = {}
    for k, v in pred.items():
        r = 0 if k.endswith("_swap") or k.startswith("color_") else repeat
        tab[k] = summaries(v, y[:len(v)], n, r, complete)
        tab[k]["complete_groups_joint"] = sum(all(y[j] == v[j] for j in [2*i, 2*i+1]) for i in strict)
        tab[k]["available_events"] = sum(available[i] and v[i] == y[i] for i in range(end))
        tab[k]["missing_events"] = sum(not available[i] and v[i] == y[i] for i in range(end))
    deltas = {}
    def compare(a, b):
        deltas[a+"_"+b] = paired(pred[a], pred[b], y, events, n)
    for prefix in ["glm_", "clip_", "centre_", "geo_", "back_clip_", "match_c_", "match_g_"]:
        for a, b in [("rgb", "point"), ("point", "axis"), ("axis", "path"), ("shuffle", "path"),
                     ("swap", "path"), ("rgb", "path")]:
            if prefix+a in pred and prefix+b in pred:
                compare(prefix+a, prefix+b)
    for m in ["axis", "path"]:
        compare("geo_"+m, "glm_"+m)
        compare("back_clip_"+m, "back_glm_"+m)
    compare("pinch", "geo_axis")
    compare("pinch", "color_geo_axis")
    compare("color_geo_axis", "color_geo_path")
    compare("color_geo_axis", "color_glm_axis")
    compare("color_geo_axis", "geo_axis")
    compare("color_centre_axis", "color_centre_path")
    for prefix in ["color_geo", "color_glm", "color_centre", "color_fixed"]:
        for condition in ["swap", "shuffle"]:
            compare(prefix+"_"+condition, ("color_centre" if prefix == "color_fixed" else prefix)+"_path")
    compare("default_support", "centre_scalar")
    compare("geo_axis", "centre_scalar")
    if not early:
        for m in ["rgb", "point", "axis", "path", "shuffle", "swap", "diagram", "only"]:
            compare("match_c_"+m, "match_g_"+m)
        extra["repeat_by_type"] = {
            k: {c: stats(v, y, [i for i in range(2*n, 2*n+repeat) if rows[i]["order"] == c])["joint"]
                for c in ("55", "66")}
            for k, v in pred.items() if not k.endswith("_swap") and not k.startswith("color_")}
    usable = [sum(v is not None for t in jobs[h]["path"]["path"] for v in t) for h in ordered[:end:2]]
    source = dict(files=plan["files"], pairs=plan["counts"], n_blocks=n, people=len({e["person"] for e in events[:end]}),
                  max_difference=max(abs(a["gap"]-b["gap"]) for a, b in plan["blocks"]),
                  gap_auc=round(auc(*[[block[j]["gap"] for block in plan["blocks"]] for j in [0, 1]]), 4),
                  complete=len(complete), complete_groups=len(whole), complete_forward=sum(i % 2 == 0 for i in complete),
                  n_points=sum(jobs[h]["point"]["point"] is not None for h in ordered[:end]),
                  n_axes=sum(jobs[h]["axis"]["axis"] is not None for h in ordered[:end]),
                  available=sum(available[:end]), missing_back=sum(not a and t == 6 for a, t in zip(available[:end], y)),
                  observed=sum(usable), possible=len(usable)*34, min_observed=min(usable), max_observed=max(usable),
                  timestamps=sum(e["matched"] for e in events[:end:2]),
                  first_missing=sum(not a for a in available[:end:2]))
    save(root/"local_scores.json", dict(target=y, predicted=pred, margins=score, available=available))
    return dict(selection=source, direct_run=perf, ranking=rank, scores=tab, changes=deltas, **extra)


def run(labels, root):
    both = {k: audit(labels, folder, early) for k, folder, early in [
        ("original", root, False), ("earlier", root/"earlier", True)]}
    base, shifted = [read(d/"local_scores.json") for d in (root, root/"earlier")]
    N = both["original"]["selection"]["n_blocks"]
    require(base["target"][:4*N] == shifted["target"])
    events = read(root/"key.json")["events"]
    both["time_change"] = {m: paired(base["predicted"][m], x, shifted["target"], events, N)
                           for m, x in shifted["predicted"].items()}
    save(root/"rail_counts.json", both)
    for k in ("original", "earlier"):
        part = both[k]
        print(k, part["selection"])
        for name, r in part["scores"].items():
            if name.endswith(("_rgb", "_point", "_axis", "_path", "_scalar")) and not name.startswith("force"):
                print(name, r["joint"], r["forward"], r["reverse"], r["groups"], r["complete_groups_joint"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    run(a.labels, a.root)
