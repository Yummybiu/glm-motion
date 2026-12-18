"""Score contact transfer, source changes and tool semantics as separate questions."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import zipfile

import numpy as np
from PIL import Image

from contact_anchor import skin, fraction
from contact_glm import QUESTIONS, inputs, visual_word
from contact_requests import PAIRS, parse, rule
from contact_track import STEPS, DEV, index, pink, read, require, times
from contact_views import OFFSETS, ROUTES, labels
from wheel_audit import encode, paired

RADIUS = 12


def distance(a, b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b)))


def hits(err):
    if not err:
        return dict(n=0)
    require(all(np.isfinite(err)))
    return dict(n=len(err), median=round(float(median(err)), 2),
                **{"p"+str(r): sum(v <= r for v in err) for r in (8, RADIUS, 20)})


def point_stats(rows):
    return {key: hits([r[key] for r in rows.values()]) for key in next(iter(rows.values()))} if rows else {}


def contrast(rows, a, b):
    return paired([(k[0], int(r[a] <= RADIUS)-int(r[b] <= RADIUS)) for k, r in rows.items()])


def propagation(errors, initial, seed, path):
    groups = Counter()
    for key, row in errors.items():
        start, end = initial[key][seed] <= RADIUS, row[path] <= RADIUS
        groups[start, end] += 1
    return dict(start_hit_end_hit=groups[True, True], start_hit_end_miss=groups[True, False],
                start_miss_end_hit=groups[False, True], start_miss_end_miss=groups[False, False])


def check_route(folder, k, rec, step, mode, seed, weights, root=None):
    row = read(folder/mode/f"{k}_{step}.json")
    meta = row["meta"]
    frames = times(rec, step, mode)
    require(meta["code"] == sha256(Path(__file__).with_name("contact_track.py").read_bytes()).hexdigest())
    require(meta["frames"] == frames and meta["seed"] == seed and meta["model"] == weights)
    require(len(meta["sha"]) == len(frames) and all(b > a for a, b in zip(frames, frames[1:])))
    for i, t in enumerate(frames):
        if str(t) in rec["pictures"]:
            require(meta["sha"][i] == rec["pictures"][str(t)]["source"])
        if root:
            f = root/(k+"_main_0_1")/"rgb"/f"{t:06d}.jpg"
            require(meta["sha"][i] == sha256(f.read_bytes()).hexdigest())
    for path in row["paths"].values():
        require(np.shape(path) == (len(frames), 2) and np.isfinite(path).all())
    if seed is not None:
        require(distance(row["paths"]["point_co"][0], seed) < .02)
    return row


def track_report(folder, records, marked, seeds, targets, dense=False, extra=False, root=None,
                 full_bridge=False, pilot=False):
    weights = read(folder/"sparse"/"17_15.json")["meta"]["model"]
    pin, middle, groups, rows = {}, {}, {}, {}
    eligible = set()
    skin_seeds = read(folder/"seeds_skin.json") if extra else {}
    for mode in ("sparse", "dense", "jump", "bridge"):
        errors, swaps, loaded = {}, {}, 0
        for k, rec in records.items():
            if ((mode == "bridge" and not full_bridge) or (mode == "dense" and not dense)) and k not in DEV:
                continue
            for j, a in enumerate(STEPS[:1] if mode in ("jump", "bridge") else STEPS):
                row = check_route(folder, k, rec, a, mode, seeds[k][j], weights, root)
                loaded += 1
                ids = row["meta"]["frames"]
                paths = row["paths"].copy()
                if extra and (mode in ("sparse", "jump") or (mode == "bridge" and not full_bridge)):
                    sec = check_route(folder/"skin", k, rec, a, mode, skin_seeds[k][j], weights, root)
                    require(sec["meta"]["sha"] == row["meta"]["sha"])
                    paths.update({"skin_"+s[6:]: v for s, v in sec["paths"].items() if s.startswith("point_")})
                if mode == "sparse":
                    rows[k, a] = row
                    if seeds[k][j] is not None:
                        middle[k, a] = dict(hands=distance(row["hand"], seeds[k][j]),
                                             color=distance(paths["auto_static"][0], seeds[k][j]))
                        if extra:
                            middle[k, a]["skin"] = distance(skin_seeds[k][j], seeds[k][j])
                if mode in ("jump", "bridge"):
                    goal = targets[k]["old"]
                    if goal is None:
                        continue
                    idx = -1
                    new = seeds[k][1]
                    require(distance(goal, new) > 2*RADIUS)
                    swaps[k, a] = {n: distance(v[idx], new) for n, v in paths.items()}
                else:
                    goal = targets[k]["end"][j]
                    require((goal is None) == (len(marked[k][j]) == 0))
                    if goal is None:
                        continue
                    idx = ids.index(rec["spans"][a]["end"]+max(marked[k][j]))
                require(seeds[k][j] is not None)
                errors[k, a] = {n: distance(v[idx], goal) for n, v in paths.items()}
                if mode == "sparse":
                    eligible.add((k, a))
                    pin[k, a] = dict(point=errors[k, a]["point_co_rigid"], auto=errors[k, a]["auto_co_rigid"])
        summary = dict(loaded=loaded, all=point_stats(errors),
                       dev=point_stats({k: v for k, v in errors.items() if k[0] in DEV}),
                       remaining=point_stats({k: v for k, v in errors.items() if k[0] not in DEV}),
                       vs_single=contrast(errors, "point_co_rigid", "point_co"))
        if extra and (mode in ("sparse", "jump") or (mode == "bridge" and not full_bridge)):
            summary["skin_vs_color"] = contrast(errors, "skin_co_rigid", "auto_co_rigid")
        if swaps:
            summary["swaps"] = {
                method: dict(old_closer=sum(e[method] < swaps[k][method] for k, e in errors.items()),
                             on_new=sum(v[method] <= RADIUS for v in swaps.values()),
                             on_old=sum(v[method] <= RADIUS for v in errors.values()))
                for method in next(iter(swaps.values()))}
            if pilot:
                summary["pilot_errors"] = {
                    k[0]: {method: [round(err, 2), round(swaps[k][method], 2)] for method, err in item.items()}
                    for k, item in errors.items() if k[0] in DEV}
        if mode in ("sparse", "jump"):
            earlier = errors
        else:
            require(errors.keys() <= earlier.keys())
            summary["vs_sparse"] = {
                m: paired([(k[0], int(e[m] <= RADIUS)-int(earlier[k][m] <= RADIUS))
                           for k, e in errors.items()]) for m in next(iter(errors.values()))}
        if mode == "sparse":
            summary["by_step"] = {s: point_stats({k: v for k, v in errors.items() if k[1] == s}) for s in STEPS}
            summary["start_end"] = {"auto": propagation(errors, middle, "color", "auto_co_rigid")}
            if extra:
                summary["start_end"]["skin"] = propagation(errors, middle, "skin", "skin_co_rigid")
        groups[mode] = summary
    require(len(eligible) == 32 and len(middle) == 44 and len(rows) == 45)
    groups["seeds"] = dict(all=point_stats(middle), missing_hand=sum(not r["hand_available"] for r in rows.values()),
                           by_step={s: point_stats({k: v for k, v in middle.items() if k[1] == s}) for s in STEPS})
    if extra:
        groups["seeds"]["skin_vs_color"] = contrast(middle, "skin", "color")
    return groups, rows, pin


def loose_call(raw, require_closed=True):
    """After-the-fact diagnostic. Never execute a partial call."""
    if raw.count("<tool_call>") != 1:
        return None
    start = raw.index("<tool_call>")
    if require_closed:
        return parse(raw[start:])
    if not raw[start:].startswith("<tool_call>request_evidence"):
        return None
    arguments = re.findall(r"<arg_key>\s*need\s*</arg_key>\s*<arg_value>\s*(contact|exposed|both|review)\s*</arg_value>", raw)
    return arguments[0] if len(arguments) == 1 else None


def route_report(responses):
    group = {}
    for name, predict in (("rule", lambda q: rule(q)), ("strict", lambda q: parse(responses[q])),
                          ("closed_with_prose", lambda q: loose_call(responses[q])),
                          ("value_only", lambda q: loose_call(responses[q], False))):
        cases = [[(predict(q), role) for q, role in pair] for pair in PAIRS]
        flat = [r for pair in cases for r in pair]
        group[name] = dict(total=len(flat), valid=sum(x is not None for x, y in flat),
                           correct=sum(x == y for x, y in flat),
                           both_right=sum(all(x == y for x, y in pair) for pair in cases),
                           out_of_scope_passed=sum(x not in (None, "review") and y == "review" for x, y in flat),
                           review_correct=sum(x == y == "review" for x, y in flat))
    return group


def read_calls(folder):
    ref = read(folder/"contact.json")
    mapping = ref["entries"]
    require(ref["archive"] == sha256((folder/"contact.zip").read_bytes()).hexdigest())
    tool, visual, pictures = {}, {}, {}
    with zipfile.ZipFile(folder/"answers.zip") as z, zipfile.ZipFile(folder/"contact.zip") as views:
        meta = json.loads(z.read("engine.json"))
        require(ref["archive"] == meta["archive"] and meta["model"] == "GLM-4.6V-Flash")
        for name, key in (("contact_glm.py", "code"), ("contact_requests.py", "requests"),
                          ("evidence_glm.py", "engine")):
            require(meta[key] == sha256(Path(__file__).with_name(name).read_bytes()).hexdigest())
        expected = {"engine.json"}
        for h, q in inputs():
            name = "tool_"+h+".json"
            expected.add(name)
            row = json.loads(z.read(name))
            require(row["visual"] == 0 and row["parsed"] == parse(row["raw"]))
            tool[q] = row
        hashes = {v["digest"] for v in mapping.values()}
        require(set(views.namelist()) == {h+".png" for h in hashes})
        for h in hashes:
            name = "crop_"+h+".json"
            expected.add(name)
            raw = views.read(h+".png")
            require(sha256(raw).hexdigest() == h)
            pictures[h] = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
            row = json.loads(z.read(name))
            require(set(row) == set(QUESTIONS) and all(x["visual"] == 64 and x["parsed"] == visual_word(x["raw"])
                                                      for x in row.values()))
            visual[h] = row
        require(set(z.namelist()) == expected and len(expected) == len(z.namelist()))
    all_frames = [v for values in visual.values() for v in values.values()]
    require(all(len({item[q]["prompt"] for item in visual.values()}) == 1 for q in QUESTIONS))
    stats = dict(tools=len(tool), images=len(visual), calls=len(all_frames), references=len(mapping),
                 invalid=sum(v["parsed"] is None for v in all_frames),
                 unsure=sum(v["parsed"] == "疑" for v in all_frames),
                 tool_p50=round(median(v["seconds"] for v in tool.values()), 4),
                 visual_p50=round(median(v["seconds"] for v in all_frames), 4))
    return stats, route_report({q: v["raw"] for q, v in tool.items()}), mapping, visual, pictures


def cv_call(picture):
    center = np.array([112, 112])
    f = skin(picture)
    pink_area = fraction(pink(picture), center, 0, 25)
    touching = fraction(f, center, 5, 34)
    return dict(contact=touching >= .13, exposed=pink_area >= .1 and touching < .13)


def local_quality(picture):
    # No time, identity, operator, post-hoc reference, or GLM prediction in this score.
    center = np.array([112, 112])
    return fraction(pink(picture), center, 0, 25)-fraction(skin(picture), center, 5, 34)


def location_labels(folder, targets, marked):
    table = read(folder/"other_frames.json")
    result = {}
    for k, group in marked.items():
        for j, offsets in enumerate(group):
            for d in offsets:
                if d not in OFFSETS:
                    continue
                key = f"{k}_{STEPS[j]}_{d}"
                point = targets[k]["end"][j] if d == max(offsets) else table.pop(key)
                require(point is not None)
                result[k, STEPS[j], d] = point
    require(not table)
    return result


def success(v):
    return int(v is not None and v["truth"]["exposed"] and v["offset_error"] <= RADIUS)


def tie_range(best, feature, count):
    """Success range from reordering events tied at the cutoff, keeping latest-frame ties fixed."""
    require(0 <= count <= len(best))
    if not count:
        return dict(tied=0, slots=0, minimum=0, maximum=0)
    threshold = sorted((r["clip"][feature] for r in best.values()), reverse=True)[count-1]
    above = [r for r in best.values() if r["clip"][feature] > threshold]
    tied = [r for r in best.values() if r["clip"][feature] == threshold]
    fixed, good = sum(map(success, above)), sum(map(success, tied))
    slots = count-len(above)
    return dict(tied=len(tied), slots=slots, minimum=fixed+max(0, slots-(len(tied)-good)),
                maximum=fixed+min(slots, good))


def quota_test(package):
    """All methods return at most one post-action frame per query. Never fill a refusal."""
    selected, ranges = {}, {}
    quality, keys = {}, {}
    for key, events in package.items():
        post = events[1:]
        quality[key] = max(post, key=lambda x: (x["quality"], x["offset"]))
        keys[key] = events[0]["hash"]
    require(len(set(keys.values())) == len(keys))
    for method in ("always", "color", "glm", "both"):
        selected[method] = {k: pick_clear(v[1:], method) for k, v in package.items()}
    for method in ("glm", "both"):
        count = sum(x is not None for x in selected[method].values())
        for kind in ("best", "late"):
            proposals = quality if kind == "best" else selected["always"]
            order = sorted(proposals, key=lambda k: (-proposals[k]["quality"], keys[k]))
            keep = set(order[:count])
            selected[kind+"_quota_"+method] = {k: (v if k in keep else None) for k, v in proposals.items()}
        for feature in ("zero", "margin", "neighbor"):
            best = {key: max(z[1:], key=lambda r: (r["clip"][feature], r["offset"]))
                    for key, z in package.items()}
            order = sorted(best, key=lambda k: (-best[k]["clip"][feature], keys[k]))
            keep = set(order[:count])
            policy = feature+"_quota_"+method
            selected[policy] = {k: (v if k in keep else None) for k, v in best.items()}
            ranges[policy] = tie_range(best, feature, count)
    results = {}
    for policy, chosen in selected.items():
        offered = [r for r in chosen.values() if r is not None]
        exposures = [r for r in offered if r["truth"]["exposed"]]
        hit = sum(r["offset_error"] <= RADIUS for r in exposures)
        results[policy] = dict(n=len(chosen), recommended=len(offered), clear=len(exposures),
                              supported=hit, uncovered=len(offered)-len(exposures),
                              off_target=len(exposures)-hit, total_errors=len(offered)-hit,
                              review=len(chosen)-len(offered),
                              p8=sum(r["offset_error"] <= 8 for r in exposures),
                              p20=sum(r["offset_error"] <= 20 for r in exposures))
    for policy, span in ranges.items():
        require(span["minimum"] <= results[policy]["supported"] <= span["maximum"])
        results[policy]["cutoff"] = span
    for method in ("glm", "both"):
        for kind in ("best", "late", "zero", "margin", "neighbor"):
            policy = kind+"_quota_"+method
            results[method][kind+"_contrast"] = paired([
                (k[0], success(r)-success(selected[policy][k])) for k, r in selected[method].items()])
    return results


def classification(rows):
    pairs = list(rows)
    return dict(n=len(pairs), tp=sum(bool(p and g) for p, g in pairs), tn=sum(bool(not p and not g) for p, g in pairs),
                fp=sum(bool(p and not g) for p, g in pairs), fn=sum(bool(not p and g) for p, g in pairs))


def pick_clear(events, policy):
    """At most one suggestion. Prefer later views; do not tune against the visual review."""
    if policy == "always":
        return events[-1]
    return next((v for v in reversed(events) if v[policy]["exposed"]), None)


def ticket(events, policy):
    chosen = pick_clear(events, policy)
    return dict(selected=chosen is not None, clear=bool(chosen and chosen["truth"]["exposed"]),
                wrong=bool(chosen and not chosen["truth"]["exposed"]), review=chosen is None)


def visual_stats(bundle):
    summary = {}
    for method in ("always", "time", "hands", "color", "glm", "both"):
        result = {}
        if method != "always":
            for task in QUESTIONS:
                result[task] = classification((v[method][task], v["truth"][task]) for z in bundle.values() for v in z)
            flips = [v for z in bundle.values() for v in z if v["truth"]["contact"] != v["truth"]["exposed"]]
            result["opposites"] = dict(n=len(flips), both_correct=sum(v[method] == v["truth"] for v in flips))
        tickets = {k: ticket(views[1:], method) for k, views in bundle.items()}
        result["tickets"] = {key: sum(v[key] for v in tickets.values()) for key in ("selected", "clear", "wrong", "review")}
        summary[method] = result
    return summary


def review(folder, records, marked, rows, targets, pins):
    stats, tools, links, visual, pictures = read_calls(folder)
    used = set()
    points = location_labels(folder, targets, marked)
    rgb = read(folder/"rgb_local.json")
    require(rgb["archive"] == sha256((folder/"contact.zip").read_bytes()).hexdigest())
    require(rgb["code"] == sha256(Path(__file__).with_name("contact_clip.py").read_bytes()).hexdigest())

    def fetch(name, center, t):
        item = links[name]
        require(item["frame"] == t and item["center"] == center)
        used.add(name)
        h = item["digest"]
        return dict(glm={q: visual[h][q]["parsed"] == "是" for q in QUESTIONS}, color=cv_call(pictures[h]),
                    quality=local_quality(pictures[h]), hash=h)

    report = dict(audit=stats, language=tools)
    for method in ROUTES:
        package = {}
        for (k, step), row in rows.items():
            if method == "point" and row["meta"]["seed"] is None:
                continue
            events = []
            for d in OFFSETS:
                t = records[k]["spans"][step]["end"]+d
                i = row["meta"]["frames"].index(t)
                xy = row["paths"][method+"_co_rigid"][i]
                variant = fetch(f"{k}_{step}_{method}_{d}", xy, t)
                near = [distance(np.array(x)*.35, xy) for x in records[k]["pictures"][str(t)]["hands"] if x is not None]
                hand = dict(contact=bool(near) and min(near) <= 45, exposed=bool(near) and min(near) > 45)
                timing = dict(contact=d < 0, exposed=d == 20)
                exposed = d in marked[k][STEPS.index(step)]
                combo = {q: variant["glm"][q] and variant["color"][q] for q in QUESTIONS}
                err = distance(xy, points[k, step, d]) if exposed else None
                clip = rgb["scores"][f"{k}_{step}_{method}_{d}"] if d > 0 else {}
                events.append(dict(truth=dict(contact=d < 0, exposed=exposed), time=timing, offset_error=err, offset=d, clip=clip,
                                   hands=hand, both=combo, **variant))
            package[k, step] = events
        report[method] = dict(all=visual_stats(package),
                              remaining=visual_stats({k: v for k, v in package.items() if k[0] not in DEV}),
                              matched=visual_stats({k: v for k, v in package.items() if rows[k]["meta"]["seed"] is not None}))
        report[method]["localized"] = quota_test(package)
        report[method]["without_dev"] = quota_test({k: v for k, v in package.items() if k[0] not in DEV})
        report[method]["same_queries"] = quota_test({k: v for k, v in package.items() if rows[k]["meta"]["seed"] is not None})
        # Latest verified clear reference, whether or not selected by a policy.
        exact = []
        for (k, a), value in pins.items():
            ref = max(marked[k][STEPS.index(a)])
            if ref not in OFFSETS:
                continue
            judgement = package[k, a][OFFSETS.index(ref)]
            exact.append((value[method] <= RADIUS, judgement))
        report[method]["at_clear_endpoint"] = dict(
            n=len(exact), located=sum(ok for ok, _ in exact),
            **{p: sum(ok and row[p]["exposed"] for ok, row in exact) for p in ("glm", "color", "both")})
    by_point, by_switch = [], []
    for k, rec in records.items():
        for j, step in enumerate(STEPS):
            center = targets[k]["end"][j]
            if center is not None:
                t = rec["spans"][step]["end"]+max(marked[k][j])
                by_point.append(fetch(f"{k}_{step}_ref", center, t))
        if targets[k]["old"] is not None:
            t = rec["spans"]["18"]["end"]-4
            new = rows[k, "18"]["meta"]["seed"]
            by_switch.append((fetch(k+"_old", targets[k]["old"], t), fetch(k+"_new", new, t)))
    require(used == set(links))
    report["references"] = dict(n=len(by_point), switch_n=len(by_switch))
    for reader in ("glm", "color"):
        report["references"][reader] = dict(exposed=sum(v[reader]["exposed"] for v in by_point),
            old_accepted=sum(i[reader]["contact"] for i, j in by_switch),
            new_accepted=sum(j[reader]["contact"] for i, j in by_switch),
            both_right=sum(not i[reader]["contact"] and j[reader]["contact"] for i, j in by_switch))
    return report


def verify_pixels(bank, root, folder, visibility):
    from tempfile import TemporaryDirectory
    from contact_views import pack
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"rebuilt.zip"
        pack(bank, root, folder, visibility, path)
        require(read(path.with_suffix(".json"))["entries"] == read(folder/"contact.json")["entries"])


def end_choices(folder, rec, marks, seeds, goals):
    """Hold the tracker, clock and evaluation points fixed when changing the source of the initial point."""
    from contact_compare import predict_seeds
    generated = predict_seeds(folder)
    for method, predicted in generated.items():
        require(predicted == read(folder/f"seeds_{method}.json"))
    weights = read(folder/"sparse"/"17_15.json")["meta"]["model"]
    out = {}
    for mode in ("sparse", "dense"):
        initial, errors = {}, {}
        drift = []
        for k, record in rec.items():
            for j, step in enumerate(STEPS):
                ref = check_route(folder, k, record, step, mode, seeds[k][j], weights)
                original = ref["paths"]["auto_co_rigid"]
                tracks = {}
                for method, predicted in generated.items():
                    row = check_route(folder/method, k, record, step, mode, predicted[k][j], weights)
                    require(row["meta"]["sha"] == ref["meta"]["sha"])
                    # Compare all four starts on the same device. The original development
                    # cache may be from a different GPU, so report its numerical drift too.
                    control = row["paths"]["auto_co_rigid"]
                    require(tracks.setdefault("hand", control) == control)
                    tracks[method] = row["paths"]["point_co_rigid"]
                drift.append(float(np.max(abs(np.asarray(tracks["hand"])-np.asarray(original)))))
                goal = goals[k]["end"][j]
                if goal is None:
                    continue
                t = record["spans"][step]["end"]+max(marks[k][j])
                idx = ref["meta"]["frames"].index(t)
                for radius in (8, 12, 20):
                    require((distance(original[idx], goal) <= radius) ==
                            (distance(tracks["hand"][idx], goal) <= radius))
                initial[k, step] = {m: distance(v[0], seeds[k][j]) for m, v in tracks.items()}
                errors[k, step] = {m: distance(v[idx], goal) for m, v in tracks.items()}
        out[mode] = dict(all=point_stats(errors),
                         max_control_drift=round(max(drift), 3),
                         remaining=point_stats({k: v for k, v in errors.items() if k[0] not in DEV}),
                         start_end={m: propagation(errors, initial, m, m) for m in tracks},
                         vs_hand={m: contrast(errors, m, "hand") for m in generated},
                         glm_vs_ring=contrast(errors, "glm", "ring"))
    return out


def location_class(error, other):
    require(min(error, other) >= 0 and max(error, other) > RADIUS)
    return "old" if error <= RADIUS else "new" if other <= RADIUS else "elsewhere"


def switches(start, finish):
    require(start.keys() == finish.keys())
    labels = ("old", "new", "elsewhere")
    table = Counter((location_class(*start[k]), location_class(*finish[k])) for k in start)
    return {a: {b: table[a, b] for b in labels} for a in labels}


def span_report(bank, folder, seeds, goals, pilot):
    from contact_span import inputs as plans, version
    from contact_split import code
    results = {}
    frame_counts = Counter()
    for k, rec, seq, predicted in plans(bank, folder):
        track = read(folder/"span"/(k+".json"))
        grid = read(folder/"split"/(k+".json"))
        jump = read(folder/"jump"/(k+"_15.json"))
        dense = read(folder/"dense"/(k+"_15.json"))
        images = {}
        for row in (jump, dense):
            meta = row["meta"]
            for t, h in zip(meta["frames"], meta["sha"], strict=True):
                require(images.setdefault(t, h) == h)
        require(sorted(images) == seq and seq[-1] == jump["meta"]["frames"][-1])
        expected = dict(frames=seq, sha=[images[t] for t in seq], model=dense["meta"]["model"])
        require(track["meta"] == dict(expected, seeds=predicted, code=version()))
        require(grid["meta"] == dict(expected, seed=seeds[k][0], code=code()))
        frame_counts[len(seq)] += 1
        candidates = {}
        for method, line in track["paths"].items():
            require(np.shape(line) == (len(seq), 2) and np.isfinite(line).all())
            candidates[method] = line[-1]
        require(set(grid["paths"]) == {a+"_"+b for a in ("sparse", "dense_start")
                                      for b in ("whole", "restart")})
        for experiment, methods in grid["paths"].items():
            length = len(seq) if experiment.startswith("dense") else len(jump["meta"]["frames"])
            require(set(methods) == {"center", "rigid"})
            for method, line in methods.items():
                require(np.shape(line) == (length, 2) and np.isfinite(line).all())
                require(distance(line[0], seeds[k][0]) < .02)
                candidates[experiment+"_"+method] = line[-1]
        require(track["paths"]["point_co_rigid"] == grid["paths"]["dense_start_restart"]["rigid"])
        old, new = goals[k]["old"], seeds[k][1]
        if old is None:
            continue
        require(distance(old, new) > 2*RADIUS)
        for name, pt in candidates.items():
            results.setdefault(name, {})[k] = (distance(pt, old), distance(pt, new))
        original = jump["paths"]["point_co_rigid"][-1]
        require(location_class(distance(original, old), distance(original, new)) ==
                location_class(*results["sparse_whole_rigid"][k]))

    def summarize(keys):
        base = "sparse_whole_rigid"
        stats = {}
        for name, items in results.items():
            subset = {k: items[k] for k in keys}
            earlier = {k: results[base][k] for k in keys}
            labels = Counter(location_class(*v) for v in subset.values())
            stats[name] = dict(**hits([v[0] for v in subset.values()]), on_new=labels["new"],
                               elsewhere=labels["elsewhere"], from_sparse=switches(earlier, subset))
        return stats

    keys = sorted(results["point_co_rigid"])
    require(len(keys) == 11 and sum(frame_counts.values()) == 15)
    out = dict(frame_counts=dict(frame_counts), all=summarize(keys),
               remaining=summarize([k for k in keys if k not in DEV]))
    if pilot:
        out["errors"] = {k: {m: [round(x, 2) for x in v[k]] for m, v in results.items()} for k in keys}
    return out


def evaluate(bank, folder, visibility, dense=False, extra=False, root=None,
             full_bridge=False, replay=False, pilot=False, choice=False, span=False):
    from contact_contract import evaluate as constrained
    rec = index(bank)
    seeds, goals = labels(folder)
    marks = read(visibility)
    require(len(rec) == 15 and rec.keys() == seeds.keys() == goals.keys() == marks.keys())
    require(sha256(visibility.read_bytes()).hexdigest() == read(bank/"verified.json")["audit"]["visibility"])
    rgb = read(folder/"rgb_local.json")
    require(rgb["labels"] == sha256(visibility.read_bytes()).hexdigest())
    require(rgb["weights"] == read(bank/"first"/"rgb.json")["weight"])
    tracks, paths, pin = track_report(folder, rec, marks, seeds, goals, dense, extra, root, full_bridge, pilot)
    if root is not None:
        verify_pixels(bank, root, folder, visibility)
    out = dict(tracking=tracks, verifier=review(folder, rec, marks, paths, goals, pin),
               constrained=constrained(folder/"contract.json"))
    if replay:
        from contact_replay import evaluate as readout
        with zipfile.ZipFile(folder/"answers.zip") as z:
            engine = json.loads(z.read("engine.json"))
        for run in ("contract", "replay"):
            meta = read(folder/(run+".json"))["meta"]
            require(all(meta[k] == engine[k] for k in ("model", "config", "template", "transformers")))
        out["replay"] = readout(folder/"replay.json")
        from contact_policy import evaluate as policy
        out["policy"] = policy(folder)
    if choice:
        from contact_compare import evaluate as rank
        out["choice"] = rank(bank, folder, root, seeds, goals)
        if dense:
            out["choice"]["transfer"] = end_choices(folder, rec, marks, seeds, goals)
    if span:
        require(choice and dense, "--span requires --choice and --dense")
        out["span"] = span_report(bank, folder, seeds, goals, pilot)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "folder", "visibility", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--dense", action="store_true")
    cli.add_argument("--extra", action="store_true")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--full-bridge", action="store_true")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--choice", action="store_true")
    cli.add_argument("--span", action="store_true")
    cli.add_argument("--pilot", action="store_true", help="Include individual development errors locally")
    a = cli.parse_args()
    report = evaluate(a.bank, a.folder, a.visibility, a.dense, a.extra, a.root,
                      a.full_bridge, a.replay, a.pilot, a.choice, a.span)
    a.dest.write_bytes((encode(report)+"\n").encode("utf8"))
    print(report["verifier"]["audit"])
