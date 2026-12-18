"""Paired evaluation. References are first used after decisions have been sealed."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from contact_track import DEV, STEPS, SIZE, index, read, require, save, times
from contact_views import labels
from retain_roles import CUES, load_hands, sha
from retain_forecast import CUTS, DECISIONS, HORIZONS, risk, proximity, pick

RADIUS = 12


def dist(xy, ref):
    return float(np.linalg.norm(np.asarray(xy)-ref))


def paired(rows, name, baseline):
    diff = {k: int(r[name] <= RADIUS)-int(r[baseline] <= RADIUS) for k, r in rows.items()}
    people = Counter()
    for key, delta in diff.items():
        people[key.split("_")[0]] += delta
    return dict(win=sum(d > 0 for d in diff.values()), loss=sum(d < 0 for d in diff.values()),
                people_up=sum(v > 0 for v in people.values()), people_down=sum(v < 0 for v in people.values()),
                people_tied=sum(v == 0 for v in people.values()))


def stats(rows, ref):
    if not rows:
        return dict(n=0)
    require(all(set(v) == set(next(iter(rows.values()))) for v in rows.values()))
    out = {}
    for name in next(iter(rows.values())):
        a = [v[name] for v in rows.values()]
        require(np.isfinite(a).all())
        out[name] = dict(median=round(float(np.median(a)), 2), vs_ref=paired(rows, name, ref),
                         **{"p"+str(r): sum(x <= r for x in a) for r in (8, 12, 20)})
    return dict(n=len(rows), ref=ref, methods=out)


def breakdown(rows, misses, ref="fingers"):
    who = {key.split("_")[0] for key in misses}
    sets = dict(all=rows, nine=misses, others=rows.keys()-misses,
                without_dev=[k for k in rows if k.split("_")[0] not in DEV],
                other_people=[k for k in rows if k.split("_")[0] not in who])
    return {k: stats({u: rows[u] for u in sorted(sub) if u in rows}, ref) for k, sub in sets.items()}


def roles_eval(folder, dest, roles, marks, seeds, targets, records):
    sources, ends, misses = {}, {}, set()
    old = {m: read(folder/("seeds_"+m+".json")) for m in ("ring", "fingers", "glm")}
    max_drift = 0.
    for key, row in roles.items():
        k, a = key.split("_")
        j = STEPS.index(a)
        s, end = seeds[k][j], targets[k]["end"][j]
        require(bool(marks[k][j]) == (end is not None))
        require(s == row["starts"]["point"])
        if s is None:
            require(end is None)
            continue
        options = row["choices"]
        coords = {m: options[row["picks"][m]]["xy"] for m in CUES}
        coords.update(hand=max(options, key=lambda x: x["hand"])["xy"], glm=old["glm"][k][j])
        require(coords["joint"] == row["starts"]["auto"])
        for name in ("ring", "fingers"):
            require(np.allclose(coords[name], old[name][k][j]))
        require(min(dist(c["xy"], coords["glm"]) for c in options) < .01)
        sources[key] = {m: dist(v, s) for m, v in coords.items()}
        sources[key]["coverage"] = min(dist(c["xy"], s) for c in options)
        if end is None:
            continue
        if sources[key]["fingers"] > RADIUS >= sources[key]["coverage"]:
            misses.add(key)
        run = read(dest/"retain_raw"/(key+".json"))
        meta = run["meta"]
        seq = times(records[k], a, "dense")
        require(meta["frames"][:25] == seq)
        at = max(marks[k][j])+4
        ends[key] = {}
        for name, path in (("point", folder), ("fingers", folder/"fingers"), ("ring", folder/"ring"),
                           ("glm", folder/"glm"), ("joint", dest/"joint")):
            data = read(path/"dense"/(key+".json"))
            m = data["meta"]
            require(m["sha"] == meta["sha"][:25] and m["frames"] == seq and m["model"] == meta["model"])
            require(m["code"] == meta["code"][1] and m["seed"] == (s if name == "point" else coords[name]))
            route = data["paths"]["point_co_rigid"]
            if name in ("point", "joint"):
                peer = run["result"]["point" if name == "point" else "auto"]["dense"]
                max_drift = max(max_drift, dist(route[-1], peer))
                require((dist(route[-1], end) <= RADIUS) == (dist(peer, end) <= RADIUS) or at != 24)
            ends[key][name] = dist(route[at], end)
            if name == "point":
                require(dist(data["paths"]["auto_static"][0], coords["hand"]) < .01)
                ends[key]["hand"] = dist(data["paths"]["auto_co_rigid"][at], end)
    available = {k: v for k, v in sources.items() if k in ends}
    return dict(source=breakdown(sources, misses), eligible=breakdown(available, misses),
                dense=breakdown(ends, misses), dense_replica_max_px=round(max_drift, 5)), dict(
        source=sources, dense=ends, errors=sorted(misses))


def class_counts(labels_and_alerts):
    out = {}
    if not labels_and_alerts:
        return dict(n=0)
    for name in labels_and_alerts[0][1]:
        pairs = [(bool(flag), p[name]) for flag, p in labels_and_alerts]
        require(all(0 <= z <= 1 for _, z in pairs))
        out[name] = dict(tp=sum(y and z >= np.exp(-.5) for y, z in pairs),
                         fp=sum(not y and z >= np.exp(-.5) for y, z in pairs),
                         mse=round(float(np.mean([(int(y)-z)**2 for y, z in pairs])), 4))
        out[name].update(tp=int(out[name]["tp"]), fp=int(out[name]["fp"]))
    return dict(n=len(labels_and_alerts), positives=sum(int(y) for y, _ in labels_and_alerts), alerts=out)


def summarize_pose(errors):
    out = {}
    for h, arr in errors.items():
        out[h] = {}
        for name in arr[0]:
            vals = [v[name] for v in arr]
            require(np.isfinite(vals).all())
            out[h][name] = dict(n=len(vals), mean=round(float(np.mean(vals)), 2),
                                median=round(float(np.median(vals)), 2),
                                beats_hold=sum(v[name] < v["hold"] for v in arr))
    return out


def alert_eval(root, dest, roles, data, marks):
    annotation = read(dest/"occlusions.json")
    seen = set()
    wrists, on_screen = ({h: [] for h in HORIZONS} for _ in range(2))
    active = Counter()
    outcomes, aux = {}, {}
    for key, row in data.items():
        k, a = key.split("_")
        offsets = marks[k][STEPS.index(a)]
        path = root/(k+"_main_0_1")/"hands.csv"
        require(sha(path) == roles[key]["hand_file"])
        sensor = load_hands(path)
        aux[key] = {}
        for d in CUTS:
            t = roles[key]["t"]+d
            now = sensor[t]
            p = row["pred"][str(d)]
            if d in DECISIONS:
                count = int(np.isfinite(now[:, 1]).all(-1).sum())
                active[count] += 1
                for i in range(2):
                    if p["hold"][i] is None:
                        continue
                    require(np.allclose(now[i, 1], p["hold"][i][0]))
                    for idx, h in enumerate(HORIZONS):
                        future = sensor[t+h, i, 1]
                        if not np.isfinite(future).all():
                            continue
                        error = {m: dist(q[i][idx], future) for m, q in p.items()}
                        wrists[h].append(error)
                        both = np.array([future, now[i, 1]])
                        if ((both >= 0) & (both < SIZE)).all():
                            on_screen[h].append(error)
            tag = None
            if d-4 in offsets:
                tag = "stable"
                if d not in offsets:
                    code = key+"_"+str(d-4)
                    tag = annotation[code]
                    require(tag in ("other", "unknown", "cover"))
                    seen.add(code)
            for source, lane in row["lanes"].items():
                views = outcomes.setdefault(source, {})
                view = lane[str(d)]
                later = proximity(sensor[t+4], view["xy"])
                current = view["distances"]["hold"]
                shared = [i for i in range(2) if current[i] is not None and later[i] is not None]
                details = dict(now=current, future=later, tag=tag, risks=view["risks"], shared=shared)
                if d in DECISIONS:
                    aux[key].setdefault(source, {})[str(d)] = risk(later)
                    if shared:
                        details.update(near=min(later[i] for i in shared) <= 24,
                                       away=min(current[i] for i in shared) > 24,
                                       scores={m: risk([v[i] for i in shared])
                                               for m, v in view["distances"].items()})
                views[key+"_"+str(d)] = details
    require(seen == set(annotation))
    score = {}
    for name, lane in outcomes.items():
        clear = [v for v in lane.values() if v["tag"] is not None]
        near = [v for v in lane.values() if "near" in v]
        score[name] = dict(near=class_counts([(v["near"], v["scores"]) for v in near]),
                           arrival=class_counts([(v["near"], v["scores"]) for v in near if v["away"]]),
                           lost=class_counts([(v["tag"] != "stable", v["risks"]) for v in clear]),
                           cover=class_counts([(v["tag"] == "cover", v["risks"]) for v in clear
                                               if v["tag"] != "unknown"]),
                           tags=dict(Counter(v["tag"] for v in clear)))
    return dict(wrists=summarize_pose(wrists), on_screen=summarize_pose(on_screen),
                support=dict(active), warning=score), aux, outcomes


def timing_class(endpoints, goal):
    """Would changing only the saved frame change binary correctness?"""
    require(set(endpoints) == set(map(str, DECISIONS)))
    n = sum(dist(xy, goal) <= RADIUS for xy in endpoints.values())
    return "always" if n == len(DECISIONS) else "never" if n == 0 else "depends"


def cache_eval(dest, roles, data, marks, seeds, targets, aux, records):
    aggregate, cases = {}, {}
    for source in ("point", "auto"):
        aggregate[source], cases[source] = {}, {}
        for lane in ("short", "switch"):
            errors, decisions, classes, timing = {}, {}, {}, {}
            for key, r in data.items():
                k, a = key.split("_")
                j = STEPS.index(a)
                if lane == "short":
                    if 20 not in marks[k][j]:
                        continue
                    goal = targets[k]["end"][j]
                else:
                    goal = targets[k]["old"]
                    if a != "15" or goal is None:
                        continue
                    new = seeds[k][1]
                    require(dist(goal, new) > 2*RADIUS)
                item = read(dest/"retain_raw"/(key+".json"))
                require(item["meta"]["starts"] == roles[key]["starts"])
                seq = item["meta"]["frames"]
                require(seq[:25] == times(records[k], a, "dense"))
                if lane == "switch":
                    require(seq[25] == records[k]["spans"]["18"]["end"]-4)
                view = r["lanes"][source]
                pred = item["result"][source]
                selected = dict(r["picks"][source])
                usable = {str(d): view[str(d)] for d in DECISIONS}
                require(pick(usable) == selected)
                require(all(u["xy"] == pred["xy"][d] for d, u in usable.items()))
                endpoints = pred["ends"][lane]
                require(set(endpoints) == set(usable))
                timing[key] = timing_class(endpoints, goal)
                # Two non-deployable diagnostics, computed only after selecting all policies.
                selected["future_tips"] = max(DECISIONS, key=lambda d:
                    (usable[str(d)]["quality"]+.5*aux[key][source][str(d)], d))
                selected["oracle"] = min(DECISIONS, key=lambda d: dist(endpoints[str(d)], goal))
                decisions[key] = selected
                errors[key] = {m: dist(endpoints[str(d)], goal) for m, d in selected.items()}
                if lane == "short":
                    errors[key]["dense"] = dist(pred["dense"], goal)
                else:
                    classes[key] = {m: ("old" if errors[key][m] <= RADIUS else
                                          "new" if dist(endpoints[str(d)], new) <= RADIUS else "elsewhere")
                                    for m, d in selected.items()}
            out = stats(errors, "quality")
            out["timing"] = dict(Counter(timing.values()))
            require(out["methods"]["oracle"]["p12"] == len(errors)-out["timing"].get("never", 0))
            out["quality_hits_when_dependent"] = sum(
                timing[k] == "depends" and v["quality"] <= RADIUS for k, v in errors.items())
            out["without_dev"] = stats({k: v for k, v in errors.items() if k.split("_")[0] not in DEV}, "quality")
            for m, details in out["methods"].items():
                if m == "dense":
                    continue
                details["vs_hold"] = paired(errors, m, "hold")
                details["vs_fixed8"] = paired(errors, m, "fixed8")
                details["changed_vs_hold"] = sum(v[m] != v["hold"] for v in decisions.values())
                details["changed_vs_quality"] = sum(v[m] != v["quality"] for v in decisions.values())
                details["selected"] = [sum(v[m] == d for v in decisions.values()) for d in DECISIONS]
                if classes:
                    details["classes"] = dict(Counter(v[m] for v in classes.values()))
            aggregate[source][lane] = out
            cases[source][lane] = dict(errors=errors, decisions=decisions, classes=classes, timing=timing)
    return aggregate, cases


def run(bank, root, folder, dest):
    records = index(bank)
    roles = read(dest/"roles.json")
    frozen = read(dest/"decisions.json")
    require(sha(dest/"roles.json") == frozen["inputs"])
    require(sha(Path(__file__).with_name("retain_forecast.py")) == frozen["version"])
    data = frozen["rows"]
    marks = read(bank/"visible.json")
    seeds, targets = labels(folder)
    require(records.keys() == seeds.keys() == marks.keys())
    require(roles.keys() == data.keys() == {k+"_"+a for k in records for a in STEPS})
    start, initial = roles_eval(folder, dest, roles, marks, seeds, targets, records)
    alerts, aux, outcomes = alert_eval(root, dest, roles, data, marks)
    cache, details = cache_eval(dest, roles, data, marks, seeds, targets, aux, records)
    totals = dict(windows=len(data), people=len(records), start=start, alerts=alerts, cache=cache,
                  external=frozen["external"])
    save(dest/"details.json", dict(roles=initial, alerts=outcomes, cache=details))
    save(dest/"counts.json", totals)
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("bank", "root", "folder", "dest"):
        cli.add_argument(field, type=Path)
    print(run(**vars(cli.parse_args()))["windows"], "windows")
