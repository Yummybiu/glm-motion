"""Paired retrieval, evidence support, counterexamples and missing-target tests."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median
import zipfile

from binding_box import BOX
from binding_views import STEPS, DELAYS, cases, grid, pose_scores, read, records as read_rows, require, uid
from evidence_glm import sha
from wheel_audit import encode, paired

D = tuple(map(str, DELAYS))
POLICIES = (*D, "bank_pose", "bank_rgb", "bank_joint", "pose", "rgb", "joint")
PINS = STEPS[:2]
PREVIEW = {"03", "09", "10"}
SECOND = {"07", "11", "20", "21", "25", "27"}


def answer(runs, ids=(32, 33), position="natural"):
    require(len(runs) == 2 and position in ("natural", "first", "box"))
    values, valid = [], []
    for sign, r in zip((1, -1), runs, strict=True):
        require(len(r["top"]) == len(r["ab"]) == 2 and all(map(math.isfinite, r["ab"])))
        i = int(position == "box" or (position == "natural" and r["top"][0] == BOX))
        values.append(sign*r["ab"][i])
        valid.append(r["top"][i] in ids)
    return dict(score=mean(values), valid=all(valid), yes=all(valid) and min(values) > 0,
                no=all(valid) and max(values) < 0, values=values)


def direction(values):
    require(len(values) == 2 and all(map(math.isfinite, values)))
    if min(values) > 0:
        return "yes"
    if max(values) < 0:
        return "no"
    return "tie" if 0 in values else "disagree"


def inspect_inputs(folder, batches):
    records, trace, times, peak, cpu = {}, {}, [], [], []
    engines, prompts = set(), set()
    counts = Counter()
    for b in batches:
        root = folder/b
        region, rgb = read(root/"index.json"), read(root/"rgb.json")
        require(not set(region) & set(records))
        data_hash = sha((root/"views.zip").read_bytes())
        require(rgb["archives"] == {b: data_hash})
        records.update(region)
        cpu.append(rgb["seconds"])
        with zipfile.ZipFile(root/"views.zip") as pics, zipfile.ZipFile(root/"box.zip") as z:
            manifest = json.loads(pics.read("plan.json"))
            meta = json.loads(z.read("engine.json"))
            md = {k: meta[k] for k in ("config", "template", "model", "labels", "gpu", "attention",
                                       "torch", "transformers", "engine", "reader", "question")}
            engines.add(json.dumps(md, sort_keys=True)+rgb["weight"])
            require(meta["labels"] == [32, 33] and data_hash == meta["archive"])
            for code, filename in (("engine", "evidence_glm.py"), ("question", "binding_glm.py"),
                                   ("reader", "binding_box.py")):
                require(meta[code] == sha(Path(__file__).with_name(filename).read_bytes()))
            require({uid(v): v for clip in region.values() for *_, v in cases(clip)} == manifest)
            require(set(manifest) == set(rgb["scores"]) and not set(manifest) & set(trace))
            require(set(z.namelist()) == {"engine.json", *(h+".json" for h in manifest)})
            hashes = {h for g in manifest.values() for h in g}
            require(len(hashes) == rgb["images"] and all(sha(pics.read(h+".png")) == h for h in hashes))
            counts["images"] += len(hashes)
            for rec in region.values():
                for step, event in rec["events"].items():
                    expected = grid(rec["spans"][step])
                    if step in rec["changes"]:
                        e = rec["changes"][step]["end"]
                        expected["change"] = [e-4, e]
                    require(expected == event["times"])
                    require(all(event["views"][k] == [rec["pictures"][str(t)]["digest"] for t in seq]
                                for k, seq in expected.items()))
                    counts["empty_pose"] += not any(event["pose"].values())
                counts["no_hands"] += sum(not any(v["hands"]) for v in rec["pictures"].values())
            for h, names in manifest.items():
                r = json.loads(z.read(h+".json"))
                require(r["images"] == names and math.isfinite(rgb["scores"][h]))
                trace[h] = dict(runs=r["runs"], rgb=rgb["scores"][h])
                counts["direction_"+direction(answer(r["runs"])["values"])] += 1
                times.append(sum(v["seconds"] for v in r["runs"]))
                for j, run in enumerate(r["runs"]):
                    require(run["visual"] == 576)
                    peak.append(run["peak_mib"])
                    prompts.add((j, run["prompt_sha"], run["initial_sha"], run["tokens"]))
                    counts["calls"] += 1
                    counts["format_box"] += run["top"][0] == BOX
                    counts["format_letter"] += run["top"][0] in meta["labels"]
                    counts["box_letter"] += run["top"][1] in meta["labels"]
                counts["valid_both"] += answer(r["runs"])["valid"]
            probe = root/"scores.zip"
            if probe.is_file():
                with zipfile.ZipFile(probe) as initial:
                    require(json.loads(initial.read("engine.json"))["archive"] == data_hash)
                    for h, names in manifest.items():
                        before = json.loads(initial.read(h+".json"))
                        require(before["images"] == names)
                        for u, v in zip(before["runs"], trace[h]["runs"], strict=True):
                            require(u["prompt_sha"] == v["initial_sha"] and u["tokens"]+1 == v["tokens"])
                            counts["probe_calls"] += 1
                            counts["probe_box"] += u["top"] == BOX
                            counts["probe_same_top"] += u["top"] == v["top"][0]
    require(len(prompts) == 2 and len(engines) == 1)
    return records, trace, dict(counts, pairs=len(trace), recordings=len(records),
                                seconds_p50=round(median(times), 4), peak_mib=round(max(peak), 1),
                                clip_seconds=round(sum(cpu), 2), visual_per_call=576)


def pick(kind, motion, vision):
    if kind in D:
        return kind
    require(kind in POLICIES and set(motion) == set(vision) == set(D))
    if kind.endswith("pose"):
        return max(D, key=lambda d: motion[d])
    if kind.endswith("rgb"):
        return max(D, key=lambda d: vision[d])
    # Shared rank for ties. A completely absent pose cannot influence the choice.
    def rank(u, d):
        return sum(u[x] > u[d] for x in D)
    return min(D, key=lambda d: (rank(motion, d)+rank(vision, d), -vision[d], int(d)))


def choices(clip, trace, kind):
    events = clip["events"]
    def hands(e, k):
        return [clip["pictures"][str(t)]["hands"] for t in e["times"][k]]
    def pair(a, b, lag):
        return uid(events[a]["views"]["A"]+events[b]["views"][lag])
    out = {}
    for a in STEPS:
        for b in STEPS:
            if kind in D:
                out[a, b] = (kind, pair(a, b, kind))
                continue
            reference = b if kind.startswith("bank_") else a
            motion = vision = dict.fromkeys(D, 0.)
            if not kind.endswith("rgb"):
                motion = pose_scores({"A": hands(events[reference], "A"),
                                      **{d: hands(events[b], d) for d in D}})
                if reference == b:
                    require(motion == events[b]["pose"])
            if not kind.endswith("pose"):
                vision = {d: trace[pair(reference, b, d)]["rgb"] for d in D}
            delay = pick(kind, motion, vision)
            out[a, b] = (delay, pair(a, b, delay))
        if "change" in events[a]["views"]:
            out[a, "change"] = ("change", pair(a, a, "change"))
    return out


def tasks(records, trace, visibility, kind, reader, position="natural", chinese=None):
    output = {}
    for k, clip in records.items():
        person = k.split("_")[0]
        selected = choices(clip, trace, kind)
        for j, a in enumerate(STEPS):
            rows = {}
            seen = set(visibility[person][j]) if visibility else set()
            for b in (*STEPS, "change"):
                if (a, b) not in selected:
                    continue
                delay, h = selected[a, b]
                r = trace[h]
                item = chinese[h] if chinese is not None else answer(r["runs"], position=position)
                val = r["rgb"] if reader == "clip" else item["score"]
                available = b == a and bool(seen & {int(delay), int(delay)-4})
                rows[b] = dict(score=val, yes=item["yes"], no=item["no"], visible=available,
                               image=h, delay=delay, ord=item["values"])
            output[person, a] = dict(rows=rows, ref=sha("".join(clip["events"][a]["views"]["A"]).encode()),
                                     possible=bool(seen))
    return output


def top(rows):
    keys = sorted(rows, key=lambda b: (-rows[b]["score"], rows[b]["image"]))
    require(len(keys) >= 2)
    return keys[0], rows[keys[0]]["score"] - rows[keys[1]]["score"]


def unique(rows):
    candidates = [b for b, v in rows.items() if v["yes"]]
    return candidates[0] if len(candidates) == 1 else None


def evaluate(items, rule="top", extra=False, transfer=False):
    require(rule in ("top", "budget", "strict", "absolute"))
    full = {key: {b: v for b, v in r["rows"].items() if extra or b != "change"}
            for key, r in items.items()}

    def priority(k, rows):
        b, gap = top(rows)
        return (-(rows[b]["score"] if rule == "absolute" else gap), items[k]["ref"])

    if transfer:
        require(rule in ("budget", "absolute") and not extra)
        calibration = {k: rows for k, rows in full.items() if k[0] not in SECOND}
        full = {k: rows for k, rows in full.items() if k[0] in SECOND}
        require(len(calibration) >= 3 and full)
    else:
        calibration = full
    ranks = sorted(priority(key, rows) for key, rows in calibration.items())
    require(len({r[1] for r in ranks}) == len(calibration))
    cut = ranks[len(calibration)//3-1]

    def select(k, rows):
        if rule == "strict":
            return unique(rows)
        b, _ = top(rows)
        return b if rule == "top" or priority(k, rows) <= cut else None

    log = {}
    for k, rows in full.items():
        _, a = k
        b = select(k, rows)
        deleted = select(k, {x: v for x, v in rows.items() if x != a})
        log[k] = dict(correct=a == b, wrong=b is not None and a != b, review=b is None,
                      supported=a == b and rows[a]["visible"], missing=deleted is not None,
                      available=rows[a]["visible"], possible=items[k]["possible"], choice=b,
                      switched=b == "change", end_swap=a in PINS and b in PINS and a != b)
    fields = ("correct", "wrong", "review", "supported", "missing", "switched", "end_swap")
    counts = {x: sum(r[x] for r in log.values()) for x in fields}
    require(counts["correct"]+counts["wrong"]+counts["review"] == len(full))
    if transfer:
        counts.update(calibration_n=len(calibration), threshold=-cut[0])
    elif rule in ("budget", "absolute"):
        require(counts["correct"]+counts["wrong"] == len(items)//3)
    return counts, log


def diagnostics(items, glm):
    def matrix(p, a, b):
        return items[p, a]["rows"][b]
    def val(p, a, b):
        return matrix(p, a, b)["score"]
    keys = list(items)
    counts = Counter()
    for p, a in keys:
        same = val(p, a, a)
        group = {b: matrix(p, a, b) for b in STEPS}
        counts["tied_high"] += top(group)[1] == 0
        counts["available"] += matrix(p, a, a)["visible"]
        counts["possible"] += items[p, a]["possible"]
        counts["correct_column"] += all(same > val(p, c, a) for c in STEPS if a != c)
        counts["correct_row"] += all(same > val(p, a, b) for b in STEPS if b != a)
        if a in PINS:
            other = PINS[1-PINS.index(a)]
            counts["pin_win"] += same > val(p, a, other)
            counts["pin_swap_A"] += same > val(p, other, a)
            counts["pin_vs_wheel"] += same > val(p, a, "30")
            if a == PINS[0]:
                counts["pin_both"] += (same > val(p, a, other) and val(p, other, other) > val(p, other, a))
                counts["pin_forward_win"] += same > val(p, a, other)
        if "change" in items[p, a]["rows"]:
            counts["take_win"] += same > val(p, a, "change")
            counts["take_n"] += 1
        if glm:
            for b, r in items[p, a]["rows"].items():
                part = ("take_" + a if b == "change" else "same" if b == a else
                        "other_pin" if a in PINS and b in PINS else "wheel_swap")
                counts[part+"_yes"] += r["yes"]
                counts[part+"_no"] += r["no"]
                counts[part+"_n"] += 1
                if a == "15" and b == "18":
                    counts["pin_forward_yes"] += r["yes"]
    return dict(counts)


def run_policy(items, is_glm):
    summary, logs = dict(checks=diagnostics(items, is_glm)), {}
    for rule in (("top", "budget", "strict") if is_glm else ("top", "budget")):
        for extra in (False, True):
            rows = items if not extra else {k: v for k, v in items.items() if "change" in v["rows"]}
            if extra and rule == "budget":
                continue
            k = rule+("_take" if extra else "")
            summary[k], logs[k] = evaluate(rows, rule, extra)
    return summary, logs


def delta(one, two, metric):
    require(one.keys() == two.keys())
    return paired([(k[0], int(v[metric])-int(two[k][metric])) for k, v in one.items()])


def verify_first(items):
    """Post-hoc. CLIP proposes a single pair. GLM can reject it, without a second chance."""
    def stage(k, remove=False):
        a = k[1]
        rows = {b: v for b, v in items[k]["rows"].items() if b != "change" and (b != a or not remove)}
        b, gap = top(rows)
        return dict(choice=b, correct=b == a, supported=rows[b]["visible"], yes=rows[b]["yes"],
                    absolute=(-rows[b]["score"], items[k]["ref"]), gap=(-gap, items[k]["ref"]))

    full = {k: stage(k) for k in items}
    deleted = {k: stage(k, True) for k in items}
    n = sum(g["yes"] for g in full.values())
    out, logs = dict(total=len(full), quota=n), {}
    for key in ("yes", "absolute", "gap"):
        if key != "yes":
            threshold = sorted(g[key] for g in full.values())[n-1] if n else (-math.inf, "")

        def accepts(v):
            return v["yes"] if key == "yes" else v[key] <= threshold

        logs[key] = {k: dict(correct=accepts(v) and v["correct"], supported=accepts(v) and v["supported"],
                             wrong=accepts(v) and not v["correct"], missing=accepts(deleted[k]))
                     for k, v in full.items()}
        out[key] = {z: sum(v[z] for v in logs[key].values()) for z in ("correct", "wrong", "supported", "missing")}
        require(out[key]["correct"]+out[key]["wrong"] == n)
        if key != "yes":
            out["paired_vs_"+key] = {z: delta(logs["yes"], logs[key], z) for z in ("correct", "supported", "missing")}
    return out


def replay_at(base, later):
    """Transfer only display support and verifier verdict, never the later ranking."""
    return {k: dict(v, rows={b: dict(r, visible=later[k]["rows"][b]["visible"],
                                     yes=later[k]["rows"][b]["yes"])
                             for b, r in v["rows"].items()}) for k, v in base.items()}


def separate(records, trace, marks):
    """Exploratory: lock the candidate by early CLIP, then show later frames of that candidate."""
    base = tasks(records, trace, marks, "4", "clip")
    result = {}
    for kind in (*D, "rgb", "pose", "joint"):
        later = tasks(records, trace, marks, kind, "glm")
        replay = replay_at(base, later)
        group = {}
        for rule in ("top", "budget"):
            counts, log = evaluate(replay, rule)
            group[rule] = counts
            group[rule+"_vs_early"] = delta(log, evaluate(base, rule)[1], "supported")
        group["confirm"] = verify_first(replay)
        result[kind] = group
    return result


def absolute_check(records, trace, marks):
    """Exploratory fixed quota using absolute top score, then replay the same source at 2s."""
    report = {}
    late = tasks(records, trace, marks, "20", "glm")
    for reader in ("clip", "glm"):
        for kind in ("4", "12", "20", "joint", "rgb"):
            items = tasks(records, trace, marks, kind, reader)
            counts, log = evaluate(items, "absolute")
            replay, log2 = evaluate(replay_at(items, late), "absolute")
            require(all(log[k]["choice"] == log2[k]["choice"] for k in log))
            report[reader+"_"+kind] = dict(selected=counts, replay=replay)
    return report


def screen_distractors(items, shifted, transfer=False):
    """Present one real but wrong operation alone. Reuse the absolute gate from the 3-way pool."""
    ranked = sorted((-max(v["score"] for b, v in x["rows"].items() if b != "change"), x["ref"])
                    for k, x in items.items() if not transfer or k[0] not in SECOND)
    require(len(ranked) >= 3)
    cut = ranked[len(ranked)//3-1]
    counts = Counter()
    for k, x in items.items():
        if k not in shifted or (transfer and k[0] not in SECOND):
            continue
        kinds = {"other_pin" if k[1] == "15" else "wheel": shifted[k]}
        if "change" in x["rows"]:
            kinds["take"] = x["rows"]["change"]["score"]
        for name, value in kinds.items():
            counts[name+"_n"] += 1
            counts[name+"_accepted"] += (-value, x["ref"]) <= cut
    return dict(counts, threshold=-cut[0])


def threshold_transfer(records, trace, marks):
    """Post-hoc stability check. The held group does not set the cutoff or quota."""
    report = {}
    late = tasks(records, trace, marks, "20", "glm")
    for reader in ("clip", "glm"):
        for kind in ("4", "12", "20", "joint", "rgb"):
            items = tasks(records, trace, marks, kind, reader)
            group = {}
            for rule in ("budget", "absolute"):
                counts, log = evaluate(items, rule, transfer=True)
                replay, log2 = evaluate(replay_at(items, late), rule, transfer=True)
                require(all(log[k]["choice"] == log2[k]["choice"] for k in log))
                group[rule] = dict(selected=counts, replay=replay)
            report[reader+"_"+kind] = group
    return report


def step_sensitivity(records, trace, marks):
    """PSR steps 12 and 15 finish together. Keep all distractors and split only the queries."""
    report = {}
    late = tasks(records, trace, marks, "20", "glm")
    for reader in ("clip", "glm"):
        for kind in ("4", "12", "20", "joint", "rgb"):
            items = tasks(records, trace, marks, kind, reader)
            group = {}
            for rule in ("top", "budget", "absolute", "strict"):
                if reader == "clip" and rule == "strict":
                    continue
                _, logs = evaluate(items, rule)
                _, replay = evaluate(replay_at(items, late), rule) if rule != "strict" else (None, None)
                parts = {}
                for name, ids in (("shared_time", ("15",)), ("single_time", ("18", "30"))):
                    keys = [k for k in logs if k[1] in ids]
                    counts = {field: sum(logs[k][field] for k in keys)
                              for field in ("correct", "wrong", "review", "missing", "supported")}
                    if replay and marks:
                        counts["late_supported"] = sum(replay[k]["supported"] for k in keys)
                    parts[name] = counts
                group[rule] = parts
            report[reader+"_"+kind] = group
    return report


def release_checks(records, trace, marks):
    """Sensitivity of early association and late replay to cohort choices and overlapping actions."""
    clean = {k: rec for k, rec in records.items()
             if all(event["start"] > rec["spans"][a]["end"]+max(DELAYS)
                    for a, event in rec["changes"].items())}
    report = {}
    for name, group in (("omit_early_take", clean),
                        ("omit_preview", {k: v for k, v in records.items() if k[:2] not in PREVIEW}),
                        ("second_batch", {k: v for k, v in records.items() if k[:2] in SECOND})):
        stages = separate(group, trace, marks)
        report[name] = dict(people=len(group), early=stages["4"]["top"], late=stages["20"]["top"],
                            supported_change=stages["20"]["top_vs_early"])
    return report


def zh_answers(folder, batches, trace):
    from binding_zh import subset
    expected = {h for b in batches for h in subset(folder/b)}
    result, counts, prompts = {}, Counter(), set()
    with zipfile.ZipFile(folder/"zh.zip") as z, zipfile.ZipFile(folder/"zh_out.zip") as out:
        plan = json.loads(z.read("plan.json"))
        require(set(plan) == expected and set(plan) <= set(trace))
        meta = json.loads(out.read("engine.json"))
        require(meta["archive"] == sha((folder/"zh.zip").read_bytes()) and
                meta["reader"] == sha(Path(__file__).with_name("binding_zh.py").read_bytes()))
        with zipfile.ZipFile(folder/batches[0]/"box.zip") as base:
            ref = json.loads(base.read("engine.json"))
            require(all(meta[k] == ref[k] for k in ("config", "model", "template", "question", "torch",
                                                    "transformers", "attention")))
        require(set(out.namelist()) == {"engine.json", *(k+".json" for k in plan)})
        for h, names in plan.items():
            pred = json.loads(out.read(h+".json"))
            require(names == pred["images"] and uid(names) == h)
            margins, valid = [], True
            for j, row in enumerate(pred["runs"]):
                require(row["visual"] == 576 and len(row["top"]) == len(row["margin"]) == 2)
                prompts.add((j, row["prompt"]))
                i = int(row["top"][0] == BOX)
                counts["calls"] += 1
                counts["format_box"] += i
                counts["valid"] += row["top"][i] in meta["ids"]
                valid = valid and row["top"][i] in meta["ids"]
                margins.append(row["margin"][i])
            require(len(margins) == 2 and all(map(math.isfinite, margins)))
            counts["direction_"+direction(margins)] += 1
            result[h] = dict(valid=valid, score=mean(margins), values=margins,
                             yes=valid and min(margins) > 0, no=valid and max(margins) < 0)
        require(len(prompts) == 2)
    return result, dict(counts, pairs=len(result))


def chinese_control(records, trace, marked, answers):
    from binding_zh import METHODS
    out = {}
    for kind in METHODS:
        items = tasks(records, trace, marked, kind, "glm", chinese=answers)
        s, _ = run_policy(items, True)
        s["take_pair"] = take_pair(items)
        out[kind] = s
    out["verify_first"] = verify_first(tasks(records, trace, marked, "rgb", "clip", chinese=answers))
    return out


def active_switch(folder, batches, records, trace, marks, chinese):
    """Later, different connector, with a real ongoing tighten action rather than a released hand."""
    from binding_shift import later
    rgb = read(folder/"shift_clip.json")
    guard = sha((folder/"shift.zip").read_bytes())
    require(guard == rgb["archive"] and rgb["weight"] == read(folder/batches[0]/"rgb.json")["weight"])
    with zipfile.ZipFile(folder/"shift.zip") as z:
        plan = json.loads(z.read("plan.json"))
        require(plan == {uid(names): names for _, _, _, names in later(records)} and len(plan) == 30)
        require(set(plan) == set(rgb["scores"]) and all(map(math.isfinite, rgb["scores"].values())))
        require(all(sha(z.read(h+".png")) == h for names in plan.values() for h in names))
    metrics = {}
    for reader in ("ab", "zh", "clip"):
        anti = {}
        if reader != "clip":
            parent = folder/batches[0]/"box.zip" if reader == "ab" else folder/"zh_out.zip"
            with zipfile.ZipFile(parent) as original, zipfile.ZipFile(folder/("shift_"+reader+".zip")) as z:
                info = json.loads(z.read("engine.json"))
                ref = json.loads(original.read("engine.json"))
                require(set(z.namelist()) == {"engine.json", *(h+".json" for h in plan)})
                require(info["archive"] == guard and all(info[k] == ref[k] for k in
                        ("template", "config", "model", "reader", "question", "torch", "transformers",
                         "gpu", "attention", "labels", "engine" if reader == "ab" else "ids")))
                for name, images in plan.items():
                    r = json.loads(z.read(name+".json"))
                    require(r["images"] == images and len(r["runs"]) == 2 and
                            all(t["visual"] == 576 and t["top"][0] == BOX for t in r["runs"]))
                    if reader == "ab":
                        anti[name] = answer(r["runs"])
                        require(anti[name]["valid"])
                    else:
                        ids = info["ids"]
                        vals = [q["margin"][int(q["top"][0] == BOX)] for q in r["runs"]]
                        ok = all(q["top"][int(q["top"][0] == BOX)] in ids for q in r["runs"])
                        require(ok and all(map(math.isfinite, vals)))
                        anti[name] = dict(score=mean(vals), yes=min(vals)>0, no=max(vals)<0)
        results = {}
        kinds = ("4", "12", "joint", "rgb")
        by_delay = {kind: tasks(records, trace, marks, kind, reader,
                                chinese=chinese if reader == "zh" else None) for kind in kinds}
        shifted = {(k[:2], a): (rgb["scores"][uid(names)] if reader == "clip" else anti[uid(names)]["score"])
                   for k, a, b, names in later(records)}
        results["absolute_gate"] = {
            kind: dict(complete=screen_distractors(items, shifted),
                       transfer=screen_distractors(items, shifted, transfer=True))
            for kind, items in by_delay.items()}
        if marks and reader != "zh":
            for d in D:
                if d not in by_delay:
                    by_delay[d] = tasks(records, trace, marks, d, reader)
            kinds += ("first_clear", "last_clear")
        for kind in kinds:
            group = {"pin_to_pin": Counter(), "pin_to_wheel": Counter()}
            for k, a, b, names in later(records):
                g = group["pin_to_pin" if a == "15" else "pin_to_wheel"]
                if kind.endswith("_clear"):
                    # Retrospective diagnostic. Never use visibility to select a deployment view.
                    valid = [by_delay[d][k[:2], a]["rows"][a] for d in D
                             if by_delay[d][k[:2], a]["rows"][a]["visible"]]
                    if not valid:
                        continue
                    left = valid[0 if kind == "first_clear" else -1]
                else:
                    left = by_delay[kind][k[:2], a]["rows"][a]
                wrong = rgb["scores"][uid(names)] if reader == "clip" else anti[uid(names)]["score"]
                g["n"] += 1
                g["true_higher"] += left["score"] > wrong
                g["tie"] += left["score"] == wrong
                if reader != "clip":
                    bad = anti[uid(names)]
                    g["different_accepted"] += bad["yes"]
                    g["different_rejected"] += bad["no"]
                    g["true_only"] += left["yes"] and not bad["yes"]
                    g["wrong_only"] += bad["yes"] and not left["yes"]
            results[kind] = {k: dict(v) for k, v in group.items()}
        metrics[reader] = results
    return metrics


def visible_control(records, trace, marked):
    """Retrospective availability check only. Select a window once per event, before making pairs."""
    seen = Counter()
    for k, clip in records.items():
        for name, slot in (("early_clear", 0), ("late_clear", -1), ("wait_20", None)):
            labels = marked[k[:2]]
            delays = {}
            for b, shown in zip(STEPS, labels, strict=True):
                possible = [d for d in D if {int(d)-4, int(d)} & set(shown)]
                if possible and (slot is not None or "20" in possible):
                    delays[b] = possible[slot] if slot is not None else "20"
            if not all(x in delays for x in PINS):
                continue
            seen[name+"_pairs"] += 1
            for reader in ("glm", "clip"):
                def value(a, b):
                    group = clip["events"]
                    row = trace[uid(group[a]["views"]["A"]+group[b]["views"][delays[b]])]
                    return row["rgb"] if reader == "clip" else answer(row["runs"])["score"]
                l, r = PINS
                u, v, x, y = value(l, l), value(l, r), value(r, l), value(r, r)
                prefix = name+"_"+reader+"_"
                seen[prefix+"forward"] += u > v
                seen[prefix+"reverse"] += y > x
                seen[prefix+"both"] += u > v and y > x
                seen[prefix+"fixed_B"] += int(u > x)+int(y > v)
    return dict(seen)


def take_pair(items):
    """Only requests with real later take actions. Count a sole distractor accepted separately."""
    out = Counter()
    for (_, a), item in items.items():
        rows = item["rows"]
        if "change" not in rows:
            continue
        correct, wrong = rows[a], rows["change"]
        out["total"] += 1
        out["take_only_yes"] += wrong["yes"]
        out["take_only_no"] += wrong["no"]
        out["correct_top"] += correct["score"] > wrong["score"]
        out["true_yes"] += correct["yes"]
        out["correct_unique"] += correct["yes"] and not wrong["yes"]
        out["wrong_unique"] += wrong["yes"] and not correct["yes"]
        out["reject_both"] += correct["no"] and wrong["no"]
    return dict(out)


def score(records, trace, marked):
    report, logs = {}, {}
    for reader in ("glm", "clip"):
        for kind in POLICIES:
            key = reader+"_"+kind
            items = tasks(records, trace, marked, kind, reader)
            data, logs[key] = run_policy(items, reader == "glm")
            if reader == "glm":
                data["take_pair"] = take_pair(items)
            report[key] = data
    contrasts = {}
    for other in ("glm_4", "glm_12", "glm_20", "glm_pose", "glm_rgb", "clip_joint", "clip_rgb", "clip_4"):
        contrasts[other] = {rule: {field: delta(logs["glm_joint"][rule], logs[other][rule], field)
                                   for field in ("correct", "wrong", "supported", "missing")}
                            for rule in logs["glm_joint"] if rule in logs[other]}
    return dict(methods=report, glm_joint_vs=contrasts,
                verify_first=verify_first(tasks(records, trace, marked, "rgb", "clip")))


def without_marks(output):
    """No private visual review was provided. Do not report fabricated zeros."""
    unavailable = {"supported", "available", "possible", "top_vs_early", "budget_vs_early"}
    if not isinstance(output, dict):
        return output
    return {k: without_marks(v) for k, v in output.items() if k not in unavailable}


def verify_sources(folder, batches, archive, root):
    """Rebuild the anonymous evidence locally and verify which PSR labels share a completion."""
    import tempfile
    from binding_views import pack
    from binding_shift import pack as shift_pack

    def compare(src, dest):
        with zipfile.ZipFile(src) as left, zipfile.ZipFile(dest) as right:
            require(sorted(left.namelist()) == sorted(right.namelist()))
            require(all(left.read(h) == right.read(h) for h in left.namelist()))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for batch in batches:
            require(Path(batch).name == batch and batch not in ("", ".", ".."))
            index = read(folder/batch/"index.json")
            for name, data in index.items():
                events = read_rows(root/name/"PSR_labels_with_errors.csv")
                for code, span in data["spans"].items():
                    same = sorted(row[1] for row in events if int(Path(row[0]).stem) == span["step"])
                    require(same == (["12", "15"] if code == "15" else [code]))
            pack(archive, root, tmp/batch, [k.split("_")[0] for k in index])
            require(read(tmp/batch/"index.json") == index)
            compare(tmp/batch/"views.zip", folder/batch/"views.zip")
        if (folder/"shift.zip").is_file():
            shift_pack(tmp, batches, tmp/"shift.zip")
            compare(tmp/"shift.zip", folder/"shift.zip")


def summarize(folder, batches, visibility=None, zh=False, shift=False):
    records, trace, info = inspect_inputs(folder, batches)
    require(len(records) == 15 and len(trace) == 703 and info["images"] == 416)
    if visibility:
        marks = read(visibility)
        require(set(marks) == {k.split("_")[0] for k in records} and
                all(len(q) == 3 and all(set(seq) <= {0, *DELAYS} for seq in q) for q in marks.values()))
        info["visibility"] = sha(visibility.read_bytes())
    else:
        marks = None
    info["box_answer_patterns"] = dict(Counter("".join("A" if v["top"][1] == 32 else
                                                      "B" if v["top"][1] == 33 else "?"
                                                      for v in item["runs"]) for item in trace.values()))
    report = dict(audit=info, complete=score(records, trace, marks), separate=separate(records, trace, marks))
    report["absolute_check"] = absolute_check(records, trace, marks)
    report["threshold_transfer"] = threshold_transfer(records, trace, marks)
    report["step_sensitivity"] = step_sensitivity(records, trace, marks)
    if marks:
        report["visible_pins"] = visible_control(records, trace, marks)
        report["release_checks"] = release_checks(records, trace, marks)
    if zh:
        zh_scores, info["chinese"] = zh_answers(folder, batches, trace)
        report["chinese"] = chinese_control(records, trace, marks, zh_scores)
    if shift:
        require(zh)
        report["active_switch"] = active_switch(folder, batches, records, trace, marks, zh_scores)
    for key, group in (("omit_preview", {k: v for k, v in records.items() if k[:2] not in PREVIEW}),
                       ("second_batch", {k: v for k, v in records.items() if k[:2] in SECOND})):
        data = score(group, trace, marks)
        report[key] = dict(people=len(group), verify_first=data["verify_first"],
                           methods={k: {col: row[col] for col in ("top", "budget", "strict") if col in row}
                                    for k, row in data["methods"].items() if "bank_" not in k})
        if zh and key == "second_batch":
            report[key]["chinese"] = chinese_control(group, trace, marks, zh_scores)
    report["readout_check"] = {}
    for position in ("first", "box"):
        for name in ("4", "12", "joint"):
            data = tasks(records, trace, marks, name, "glm", position)
            report["readout_check"][position+"_"+name] = {r: evaluate(data, r)[0] for r in ("top", "strict")}
    return report if marks else without_marks(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("batches", nargs="+")
    parser.add_argument("--visibility", type=Path)
    parser.add_argument("--verify-sources", type=Path, nargs=2, metavar=("AR_ZIP", "RECORDINGS"))
    parser.add_argument("--zh", action="store_true")
    parser.add_argument("--shift", action="store_true")
    a = parser.parse_args()
    if a.verify_sources:
        verify_sources(a.folder, a.batches, *a.verify_sources)
    report = summarize(a.folder, a.batches, a.visibility, a.zh, a.shift)
    a.dest.write_bytes((encode(report)+"\n").encode("utf8"))
    print(report["audit"])
