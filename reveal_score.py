"""Audit equal RGB budgets from frozen action views, optional sensor packets and GLM logits."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import numpy as np

from contact_track import read, require, save
from couple_cv import location
from couple_plan import sha_digest
from couple_score import decode, within, position, usable
from evidence_glm import sha
from pivot_score import match
from pivot_tasks import ORDER
from reveal_cv import digest, follow, inside, SENSORS
from reveal_plan import FIRST, SLOTS, MODES, routes, plan

BASE = ("before", "after", "cv", "glm")
FOCUS = ("base","both","before_cv","after_cv","cv_cv","cv_hold","cv_velocity",
         "cv_anchored","cv_glm","cv_dummy","glm_cv","glm_anchored","glm_glm","glm_dummy")


def verify_glm(root, jobs, observations, tag, modes):
    archive = root/(tag+".zip")
    scores = read(root/(tag+"_out.json"))
    metadata, rows = scores["meta"], scores["rows"]
    require(metadata["sha"] == digest(archive))
    for name, key in (("evidence_glm","engine"),("reveal_glm","runner")):
        require(metadata[key] == digest(Path(__file__).with_name(name+".py")))
    with ZipFile(archive) as z:
        records = json.loads(z.read("rows.json"))
        names = {f+".png" for r in records.values() for f in r["frames"]}
        require(set(z.namelist()) == names | {"rows.json"} and len(z.namelist()) == len(names)+1)
        for name in names:
            require(sha(z.read(name)) == name[:-4])
    out = {h:{} for h in jobs}
    expected = set()
    for h,job in jobs.items():
        obs = observations[h]
        for mode in modes:
            i = sha_digest([h,mode])
            expected.add(i)
            side = mode.split("_")[-1]
            frames = list(obs["base"])
            if side != "first":
                frames.append(frames[1] if mode.startswith("dummy") else obs["slots"][side]["png"])
            require(records[i] == dict(frames=frames, side=side, p=job["pair"]["p"], q=job["pair"]["q"]))
            require(len(rows[i]["top"]) == len(rows[i]["gap"]) == 2)
            out[h][mode] = decode(rows[i], False)
    require(set(rows) == set(records) == expected)
    counts = Counter(r["side"] for r in records.values())
    require(set(metadata["prompts"]) == set(counts))
    logs = scores["logs"]
    require(sum(t["n"] for t in logs) == len(rows))
    for side,n in counts.items():
        require(sum(t["n"] for t in logs if t["side"] == side) == n)
    visual = 432 if tag == "start" else 576
    require(all(t["visual"] == visual and t["seconds"] > 0 for t in logs))
    model = scores["model"]
    top = [t for r in rows.values() for t in r["top"]]
    stats = dict(inputs=len(rows), logits=len(top), visual_per_order=visual,
                 top_ab=sum(t in model["labels"] for t in top), peak_mib=scores["peak"],
                 seconds=round(sum(x["seconds"] for x in logs),2),
                 swapped={m:dict(agree=sum(r[m]["first"] == r[m]["swapped"] and r[m]["first"] is not None for r in out.values()),
                                 ties=sum(r[m]["pick"] is None for r in out.values()),
                                 option0=sum(r[m]["pick"] == 0 for r in out.values())) for m in modes})
    return out, stats, {k:model[k] for k in ("model","gpu","torch","transformers","attention","config","template","labels")}


def verify(root, old):
    locked = read(root/"locked.json")
    require({"plan.json","hashes.json","visible.json"} <= set(locked))
    for f,check in locked.items():
        require(Path(f).name == f and digest(root/f) == check)
    jobs = plan(old,root)["jobs"]
    source = read(root/"hashes.json")
    raw = read(root/"observations.json")
    rows, meta = raw["rows"], raw["meta"]
    require(meta["reader"] == digest(Path(__file__).with_name("reveal_cv.py")))
    require(meta["plan"] == locked["plan.json"] and meta["hashes"] == locked["hashes.json"])
    require(set(jobs) == set(raw["errors"]) == set(rows) == set(source))
    if meta["forecast"]:
        require(meta["forecast"] in locked.values())
    for h, job in jobs.items():
        require(set(rows[h]["slots"]) == set(source[h]) == set(SLOTS))
        require(rows[h]["first"] in FIRST and len(rows[h]["base"]) == 3)
        for side in FIRST:
            alarms = rows[h]["slots"][side]["risks"]
            require(set(alarms) == set(SENSORS[:3 if meta["forecast"] else 2]))
    prior = read(old/"reference.json")
    require(digest(old/"marks.json") == prior["marks.json"])
    for f,k in (("couple_inputs","code"),("couple_cv","cv")):
        require(digest(Path(__file__).with_name(f+".py")) == read(old/"candidates.json")["meta"][k])
    marks = read(old/"marks.json")
    visible = read(root/"visible.json")
    require(set(marks) == set(visible) == set(jobs))
    for v in visible.values():
        require(set(v) == set(SLOTS) and all(p is None or (len(p) == 2 and inside(p)) for p in v.values()))
    if "order.json" in locked:
        order = read(root/"order.json")
        require(len(order) == len(jobs) and set(order) == set(jobs))
    start, a, m = verify_glm(root,jobs,rows,"start",MODES[:1])
    rest, b, n = verify_glm(root,jobs,rows,"follow",MODES[1:])
    require(m == n)
    glm = {h:dict(start[h],**rest[h]) for h in jobs}
    current = [x for t in jobs.values() for x in t["frames"]]
    extra = [x for t in source.values() for x in t.values()]
    require(not set(current).intersection(extra))
    counts = Counter(current+extra)
    repeated = {jobs[h]["k"] for h in jobs if any(counts[x] > 1 for x in jobs[h]["frames"]+list(source[h].values()))}
    metadata = dict(start=a,follow=b,model={k:m[k] for k in ("model","torch","transformers","gpu","attention")},
                    base_unique=len(set(current)), extra_unique=len(set(extra)), repeated_clips=len(repeated))
    return jobs, raw, glm, visible, marks, metadata, repeated


def choose(index, options, fallback):
    require(index in (None,0,1) and fallback in options)
    return fallback if index is None else options[index]


def route(first, policy, lookup, decision):
    """The only image passed to a follow-up policy is its own first return."""
    options = routes(first)
    if policy == "stop":
        return (first,)
    if policy in ("stay","cross"):
        return first,options[int(policy == "cross")]
    if policy in ("glm","dummy"):
        mode = first if policy == "glm" else "dummy_"+first
        # On a tied dummy read, never fall back to pixels from a real receipt.
        return first,choose(decision(mode), options, options[1])
    return first,follow(first,lookup(first),policy)


def paths(row, glm):
    opts = dict(before=FIRST[0], after=FIRST[1], cv=row["first"],
                glm=choose(glm["first"]["pick"], FIRST, row["first"]))
    yield "base", ()
    yield "both", FIRST
    for name, start in opts.items():
        yield name, (start,)
        if name in FIRST:
            yield name+"_stay", (start,start+"4")
        for policy in ("cv","glm","dummy",*row["slots"][start]["risks"]):
            yield name+"_"+policy, route(start,policy,row["slots"].__getitem__,lambda m:glm[m]["pick"])


def readback(job, path, lookup):
    require(len(path) <= 2 and (not path or path[0] in FIRST))
    require(len(path) < 2 or path[1] in routes(path[0]))
    best, key = None, None
    # Stable tie break independent of read order.
    for m in sorted(path):
        hit = lookup(m)["hit"]
        if hit and (not best or hit["score"] > best["score"]):
            best, key = hit, m
    pair = dict(job["pair"])
    if best:
        pair["q"] = best["q"]
    value = location(pair,"both",job["axis"])
    return dict(path=list(path), key=key, value=value, q=pair["q"])


def success(v, step):
    return v not in (None,0) and (v > 0) == (step in ("15","17"))


def annotate(rec, step, mark, visible, slots):
    path, key = rec["path"], rec["key"]
    selected = [m for m in path if visible[m] is not None]
    hit = [m for m in selected if slots[m]["hit"] and within(slots[m]["hit"]["point"],visible[m])]
    return dict(rec, seen=bool(selected), new=bool(selected) and mark["q_grade"] < 2,
                found=bool(hit), accepted=bool(key), verified=key in hit,
                miss=key in selected and key not in hit,
                unresolved=key is not None and key not in selected,
                q_ok=bool(usable(mark,"q",True) and within(rec["q"],mark["q"])),
                correct=success(rec["value"],step))


def clip_values(records, name, strict=False):
    steps = ORDER if len(records)==4 else ORDER[2:]
    require(set(records) == set(steps))
    vals = [records[s]["methods"][name] for s in steps]
    return [r["value"] if not strict or r["accepted"] else None for r in vals], steps


def verdicts(records, name):
    v, steps = clip_values(records,name)
    if len(steps) == 2:
        return []
    choices = [match(q,*v[2:]) for q in v[:2]]
    return ["defer" if i is None else "hit" if i == j else "wrong" for j,i in enumerate(choices)]


def total(records, name, strict=False):
    groups = list(records.values())
    counts = Counter()
    for group in groups:
        values, steps = clip_values(group,name,strict)
        counts.update(position(values,steps))
    return dict(counts)


def compare(flags_a, flags_b):
    require(len(flags_a)==len(flags_b))
    return dict(gain=sum(int(y and not x) for x,y in zip(flags_a,flags_b)),
                loss=sum(int(x and not y) for x,y in zip(flags_a,flags_b)))


def paired(records, old, new):
    events = [r for group in records.values() for r in group.values()]
    a,b = [[r["methods"][name] for r in events] for name in (old,new)]
    first = [v for group in records.values() for v in verdicts(group,old)]
    last = [v for group in records.values() for v in verdicts(group,new)]
    return dict(route_changes=sum(x["path"] != y["path"] for x,y in zip(a,b)),
                set_changes=sum(set(x["path"]) != set(y["path"]) for x,y in zip(a,b)),
                value_changes=sum(x["value"] != y["value"] for x,y in zip(a,b)),
                queries=dict(Counter(i+"_"+j for i,j in zip(first,last))),
                **{k:compare([r[k] for r in a],[r[k] for r in b])
                   for k in ("seen","new","verified","correct")})


def totals(records, name):
    events = [r["methods"][name] for group in records.values() for r in group.values()]
    size = len(events[0]["path"])
    require(all(len(r["path"]) == size for r in events))
    require(all(int(r["accepted"]) == r["verified"] + r["miss"] + r["unresolved"] for r in events))
    return dict(frames=3+size, before=sum(bool(r["path"]) and r["path"][0]=="before" for r in events),
                stay=sum(size==2 and r["path"][1].endswith("4") for r in events),
                new_verified=sum(r["new"] and r["verified"] for r in events),
                **{k:sum(r[k] for r in events) for k in
                   ("seen","new","found","accepted","verified","miss","unresolved","q_ok","correct")})


def sensor_stats(errors, rows):
    out = {}
    for selection in ("both","cv","glm"):
        table = defaultdict(lambda:[[],[],[]])
        counts = Counter()
        for h,v in errors.items():
            r = rows[h]
            for side in FIRST if selection=="both" else [r["methods"][selection]["path"][0]]:
                counts["attempts"] += 1
                counts["available"] += int(r["alarms"][side]["hold"] is not None)
                for name,x in v[side].items():
                    for hand in x:
                        table[name]
                        for d,err in enumerate(hand):
                            if err is not None:
                                table[name][d].append(err)
        lengths = [list(map(len,q)) for q in table.values()]
        require(all(n == lengths[0] for n in lengths))
        out[selection] = dict(counts, wrists=lengths[0],
                mean_px={name:[round(float(np.mean(x)),3) if x else None for x in triplet]
                         for name,triplet in table.items()})
    return out


def decisive(rows, visible, first):
    """Only one of two follow-up choices can supply the first confirmed point."""
    out = Counter()
    for h,r in rows.items():
        path = r["methods"][first]["path"]
        require(len(path)==1)
        a = path[0]
        good = [m for m in routes(a) if visible[h][m] is not None]
        if visible[h][a] is not None:
            out["already"] += 1
        elif len(good)==1:
            out["decisive"] += 1
            out["stay_needed" if good[0].endswith("4") else "switch_needed"] += 1
            for policy in ("cv","hold","velocity","anchored","glm","dummy"):
                followup = r["methods"].get(first+"_"+policy)
                if followup:
                    out[policy] += int(followup["path"][1] == good[0])
        else:
            out["either" if good else "neither"] += 1
    return dict(out)


def cohort(jobs, pool):
    groups = defaultdict(list)
    for h,j in jobs.items():
        groups[j["k"]].append(h)
    info = {}
    for k,keys in groups.items():
        item = pool[k]
        maintenance = item["split"] == "maintenance"
        events = item["events"]
        require(len(keys) == (4 if maintenance else 2))
        same = events["15"]["t"] < events["18"]["t"]
        if maintenance:
            same = same == (events["17"]["t"] < events["20"]["t"])
        complete = all(jobs[h]["axis"] is not None for h in keys)
        info[k] = dict(split=item["split"], person=item["person"], same=same,
                       pilot=maintenance and not same and complete)
    return info


def audit(root, old):
    jobs, raw, glm, visible, marks, meta, repeated = verify(root,old)
    info = cohort(jobs,read(old/"plan.json")["pool"])
    people = {r["person"] for r in info.values() if r["pilot"]}
    rows, clips = {}, defaultdict(dict)
    stages = defaultdict(Counter)
    opportunities = defaultdict(Counter)
    for h,job in jobs.items():
        step, k = job["s"], job["k"]
        obs = raw["rows"][h]
        slots = obs["slots"]
        v, mark = visible[h], marks[h]
        # Policy and fusion are blind to all references. Annotate after the decisions.
        methods = {n:readback(job,p,slots.__getitem__) for n,p in paths(obs,glm[h])}
        scored = {n:annotate(r,step,mark,v,slots) for n,r in methods.items()}
        keys = [m for m in SLOTS if v[m] is not None]
        found = [m for m in keys if slots[m]["hit"] and within(slots[m]["hit"]["point"],v[m])]
        status = "correct" if scored["base"]["correct"] else (
            "missing" if scored["base"]["value"] in (None,0) else "wrong")
        opportunities[status].update(events=1, available=int(bool(keys)), found=int(bool(found)))
        stages[step].update(events=1, candidates=len(keys), available=int(bool(keys)),
            visible_before=int(any(v[m] for m in ("before","before4"))),
            visible_after=int(any(v[m] for m in ("after","after4"))),
            new=int(bool(keys) and mark["q_grade"]<2),
            old_strict=int(bool(usable(mark,"q",True))),
            registered=sum(slots[m]["registered"] for m in keys),
            axis=sum(slots[m]["axis"] is not None for m in keys),
            base_axis=len(keys)*int(bool(job["axis"])),
            auto_slots=len(found), auto_events=int(bool(found)))
        row = dict(k=k,s=step, methods=scored, visible=keys, found=found,
                   alarms={m:slots[m]["risks"] for m in FIRST},glm=glm[h])
        require(step not in clips[k])
        rows[h] = clips[k][step] = row
    names = list(next(iter(rows.values()))["methods"])
    require(all(set(r["methods"]) == set(names) for r in rows.values()))
    focus = [n for n in FOCUS if n in names]
    maintenance = {k:g for k,g in clips.items() if info[k]["split"] == "maintenance"}
    assembly = {k:g for k,g in clips.items() if info[k]["split"] == "assembly"}
    require(len(assembly)+len(maintenance) == len(clips))
    def tables(group, methods):
        return {n:total(group,n) for n in methods}
    report = dict(protocol=meta, events=len(jobs), clips=len(info), people=len({r["person"] for r in info.values()}),
                  evidence=dict(stages), opportunities=dict(opportunities),
                  decisive={n:decisive(rows,visible,n) for n in BASE},
                  logit_receipt={m:sum(z[m]["margin"]!=z["dummy_"+m]["margin"] for z in glm.values())
                                 for m in FIRST},
                  sensors=sensor_stats(raw["errors"],rows),
                  routes={n:totals(clips,n) for n in names},
                  assembly=tables(assembly,names),maintenance=tables(maintenance,names))
    report["no_fallback"] = {name:{n:total(group,n,True) for n in focus}
                             for name,group in (("assembly",assembly),("maintenance",maintenance))}
    slices = dict(pilot={k:g for k,g in maintenance.items() if info[k]["pilot"]},
                  reverse={k:g for k,g in maintenance.items() if not info[k]["same"]},
                  same={k:g for k,g in maintenance.items() if info[k]["same"]},
                  rest={k:g for k,g in clips.items() if info[k]["person"] not in people},
                  distinct={k:g for k,g in clips.items() if k not in repeated})
    report["slices"] = {}
    for key,group in slices.items():
        report["slices"][key] = dict(n=len(group),events=sum(map(len,group.values())),
            available=sum(bool(r["visible"]) for g in group.values() for r in g.values()),
            routes={n:dict(seen=totals(group,n)["seen"], verified=totals(group,n)["verified"]) for n in focus},
            assembly=tables({k:g for k,g in group.items() if k in assembly},focus),
            maintenance=tables({k:g for k,g in group.items() if k in maintenance},focus))
    pairs = [("base",n) for n in names if n!="base"] + [
        ("both","cv_cv"), ("both","glm_glm"), ("cv","glm"),
        ("cv_cv","glm_cv"), ("cv_cv","glm_glm"), ("cv_cv","glm_anchored"),
        ("cv_anchored","glm_glm"), ("cv_glm","glm_glm")]
    for f in BASE:
        pairs.extend((f+"_"+a, f+"_"+b) for a,b in (
            ("cv","glm"),("dummy","glm"),("cv","anchored"),("hold","anchored"),("velocity","anchored")))
    report["changes"] = {x+"-to-"+y:paired(clips,x,y) for x,y in pairs if x in names and y in names}
    save(root/"detail.json",rows)
    save(root/"summary.json",report)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("old",type=Path)
    result=audit(**vars(cli.parse_args()))
    print("policy frames seen accepted verified absolute maintenance(hit/wrong/defer/joint) assembly")
    for name,r in result["routes"].items():
        m=result["maintenance"][name]
        print(name, r["frames"], r["seen"], r["accepted"], r["verified"], r["correct"],
              *(m[f] for f in ("hit","wrong","abstain","joint")),result["assembly"][name]["all_ok"])
