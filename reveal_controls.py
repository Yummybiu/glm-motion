"""Exploratory controls after the primary reveal table. No modification of its forecasts or policies."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import re

from contact_track import read, require, save
from couple_cv import location
from couple_plan import sha_digest
from couple_score import within, position
from pivot_tasks import ORDER
from reveal_cv import digest, project, relative, inside
from reveal_direct import unique
from reveal_plan import FIRST, SLOTS, MODES
from reveal_score import (choose, route, readback, annotate, total, totals, paired, success, verify,
                          audit, cohort, FOCUS, verdicts)
from reveal_tool import parse


def single_call(raw, side):
    """Only discard ordinary leading commentary, never repair the argument itself."""
    prefix, marker, rest = raw.partition("<tool_call>")
    if not marker or re.search(r"<[|/a-zA-Z]",prefix):
        return None
    return parse(marker+rest,side)


def native_results(root, jobs, model):
    strict = {h:{} for h in jobs}
    ordinary = {h:{} for h in jobs}
    report = {}
    for tag,modes in (("start",MODES[:1]),("follow",MODES[1:])):
        z = read(root/(tag+"_tool.json"))
        require(z["meta"]["archive"] == digest(root/(tag+".zip")))
        for f in ("reveal_glm","reveal_tool","evidence_glm"):
            require(z["meta"]["code"][f] == digest(Path(__file__).with_name(f+".py")))
        require(all(z["model"][k] == model[k] for k in model))
        reference = read(root/(tag+"_out.json"))["model"]
        require(all(z["model"][k]==reference[k] for k in ("config","template")))
        expected = {sha_digest([h,m]) for h in jobs for m in modes}
        require(set(z["rows"]) == expected)
        counts = Counter(m.split("_")[-1] for m in modes)
        require(set(z["meta"]["prompts"]) == set(counts))
        for side,n in counts.items():
            require(sum(t["n"] for t in z["logs"] if t["side"]==side) == n*len(jobs))
        require(sum(t["n"] for t in z["logs"]) == len(expected))
        require(all(t["visual"] == (432 if tag=="start" else 576) for t in z["logs"]))
        report[tag] = dict(calls=len(expected), seconds=round(sum(t["seconds"] for t in z["logs"]),2),
                           generated=sum(t["generated"] for t in z["rows"].values()), peak_mib=z["peak"])
        for h in jobs:
            for mode in modes:
                side = mode.split("_")[-1]
                result = z["rows"][sha_digest([h,mode])]
                p = parse(result["raw"],side)
                require(p == result["pick"] and 0<=result["generated"]<=40)
                strict[h][mode] = p
                ordinary[h][mode] = single_call(result["raw"],side)
                require(p is None or p==ordinary[h][mode])
    for name,d in (("strict",strict),("prefix",ordinary)):
        report[name] = {m:dict(option0=sum(v[m]==0 for v in d.values()),
                               option1=sum(v[m]==1 for v in d.values()),
                               invalid=sum(v[m] is None for v in d.values())) for m in MODES}
        report[name]["change"] = {s:sum(v[s]!=v["dummy_"+s] for v in d.values()) for s in FIRST}
    return strict, ordinary, report


def tool_paths(initial, decisions):
    first = choose(decisions["first"],FIRST,initial)
    yield "first", (first,)
    for name,start in (("free",first),("before","before"),("after","after"),("cv",initial)):
        for mode in ("glm","dummy"):
            result = route(start,mode,None,decisions.__getitem__)
            yield name+("_dummy" if mode=="dummy" else "_real"), result


def oracle_read(job, slots, labels, path, direct=False):
    """Score only. First confirmed target on a frame with an axis, without optimizing on correctness."""
    for m in path:
        point, axis = labels[m], slots[m]["axis"]
        if point is None or axis is None:
            continue
        if direct:
            return m,location(dict(q=point),"q",axis)
        if job["axis"] is not None:
            q = project(job["axis"],relative(axis,point))
            if inside(q):
                return m,location(dict(p=job["pair"]["p"],q=q),"both",job["axis"])
    return None,None


def counterfactuals(job, slots, candidates, labels, base, path):
    current = base["value"]
    hit = unique(path,candidates)
    value = hit[1]["value"] if hit else None
    for name,allow in (("fill", current in (None,0)),("overwrite",True)):
        key = hit[0] if hit and allow else None
        yield name, key, value if key else current, bool(key and within(hit[1]["point"], labels[key]))
    for direct in (False,True):
        key,value = oracle_read(job,slots,labels,path,direct)
        yield ("ref_local" if direct else "ref_project"), key, value if key else current, bool(key)


def counter_summary(clips, assembly, maintenance, pilot, name):
    seen = [g["methods"][name] for t in clips.values() for g in t.values()]
    change = paired(clips,"base",name)
    return dict(used=sum(bool(r["key"]) for r in seen), verified=sum(r["verified"] for r in seen),
                hit_position=sum(r["correct"] for r in seen), delta=change["correct"],queries=change["queries"],
                assembly=total(assembly,name),maintenance=total(maintenance,name),pilot=total(pilot,name))


def audit_fills(maintenance, name):
    """How many newly answered queries actually cite a pre-marked visible point?

    Each query depends on one removal and both replacements. The same unsupported
    fill can appear in two queries. Point labels are score-only positive references.
    """
    counts = Counter()
    for group in maintenance.values():
        baseline = verdicts(group,"base")
        updated = verdicts(group,name)
        for i,(a,b) in enumerate(zip(baseline,updated)):
            if a != "defer" or b == "defer":
                continue
            points = [group[s]["methods"][name] for s in (("17","20")[i],"15","18")]
            supplied = [p for p in points if p["key"]]
            require(bool(supplied))
            verified = all(p["verified"] for p in supplied)
            counts[b+("_supported" if verified else "_unconfirmed")] += 1
    return dict(counts)


def ceiling(clips, choices):
    """Per clip exhaustive bound, including consistency of a shared repair candidate.

    Ground truth chooses a different route per event. This is not a deployable policy.
    """
    counts = Counter()
    for group in clips.values():
        steps = ORDER if len(group)==4 else ORDER[2:]
        require(set(steps)==set(group))
        options = [{group[s]["methods"][k]["value"] for k in choices} for s in steps]
        scores = [position(vals,steps) for vals in product(*options)]
        counts["clips"] += 1
        counts["possible_absolute"] += max(r["correct"] for r in scores)
        counts["possible_all"] += max(r["all_ok"] for r in scores)
        if len(steps)==4:
            best = max(scores,key=lambda r:(r["joint"],r["hit"],-r["wrong"]))
            counts.update({k:best[k] for k in ("joint","hit","wrong","abstain")})
    return dict(counts)


def run(root,old,native=False):
    report = audit(root,old)
    jobs, raw, glm, labels, marks, meta, _ = verify(root,old)
    info = cohort(jobs,read(old/"plan.json")["pool"])
    rows = read(root/"detail.json")
    data = read(root/"direct.json")
    require(data["source"] == digest(root/"observations.json"))
    require(data["code"] == digest(Path(__file__).with_name("reveal_direct.py")))
    require(set(data["rows"]) == set(jobs))
    out = {}
    if native:
        strict, ordinary, out["native"] = native_results(root,jobs,meta["model"])
    clips = defaultdict(dict)
    readers = ("both","reverse_both","before_stay","after_stay","cv_cv","cv_hold","cv_velocity","cv_anchored",
               "glm_glm","glm_anchored","cv_glm","prefix_free_real")
    for h,j in jobs.items():
        obs = raw["rows"][h]
        slots = obs["slots"]
        methods = rows[h]["methods"]
        clips[j["k"]][j["s"]] = rows[h]
        back = readback(j,FIRST[::-1],slots.__getitem__)
        methods["reverse_both"] = annotate(back,j["s"],marks[h],labels[h],slots)
        require(all(v == methods["both"][k] for k,v in methods["reverse_both"].items() if k!="path"))
        if native:
            for tag,choices in (("strict",strict),("prefix",ordinary)):
                for name,path in tool_paths(obs["first"],choices[h]):
                    r = readback(j,path,slots.__getitem__)
                    methods[tag+"_"+name] = annotate(r,j["s"],marks[h],labels[h],slots)
        candidates = data["rows"][h]
        require(set(candidates)==set(SLOTS))
        for name in readers:
            if name not in methods:
                continue
            path = methods[name]["path"]
            for t,key,value,ok in counterfactuals(j,slots,candidates,labels[h],methods["base"],path):
                rec = dict(methods[name],value=value,verified=ok,key=key,correct=success(value,j["s"]))
                methods[name+"@"+t] = {k:rec[k] for k in ("path","value","key","correct","seen","new","verified")}
    assembly = {k:g for k,g in clips.items() if info[k]["split"]=="assembly"}
    maintenance = {k:g for k,g in clips.items() if info[k]["split"]=="maintenance"}
    pilot = {k:g for k,g in clips.items() if info[k]["pilot"]}
    main = ["both","reverse_both","before_stay","after_stay"]
    out["ceiling"] = {name:{k:ceiling(g,opts) for k,g in (
        ("assembly",assembly), ("maintenance",maintenance), ("pilot",pilot))}
        for name,opts in (("five",main), ("five_or_keep",main+["base"]),
                          ("up_to_five",main+["base","before","after"]),
                          ("fill",[n+"@fill" for n in main]),
                          ("reference_local",[n+"@ref_local" for n in main]))}
    names = list(next(iter(rows.values()))["methods"])
    for n in FOCUS:
        if n in names:
            require(totals(clips,n)==report["routes"][n])
    if native:
        out["tools"] = {n:dict(routes=totals(clips,n),maintenance=total(maintenance,n),
                         assembly=total(assembly,n),pilot=total(pilot,n),
                         vs_cv=paired(clips,"cv_cv",n),vs_base=paired(clips,"base",n))
                         for n in names if n.startswith(("prefix_","strict_")) and "@" not in n}
        out["response"] = {n:paired(clips,n.replace("_real","_dummy"),n)
                           for n in out["tools"] if n.endswith("_real")}
    out["readers"] = {n:counter_summary(clips,assembly,maintenance,pilot,n) for n in names if "@" in n}
    out["support"] = {n:audit_fills(maintenance,n) for n in names if n.endswith("@fill")}
    out["transfer"] = {}
    for n in readers:
        if n not in names:
            continue
        comparable = [r["methods"][n] for h,r in rows.items() if marks[h]["role"]
                      and marks[h]["q_grade"]==2 and r["methods"][n]["verified"]]
        out["transfer"][n] = dict(comparable=len(comparable), projected=sum(x["q_ok"] for x in comparable))
    rest = {k:g for k,g in maintenance.items() if k not in pilot}
    out["other_maintenance"] = {n:total(rest,n) for n in names if n.endswith("@fill") or n=="base"}
    repeat_free = {k:g for k,g in maintenance.items() if len({
        frame for j in jobs.values() if j["k"]==k for frame in j["frames"]})==3*len(g)}
    out["unique_base_maintenance"] = {n:total(repeat_free,n) for n in names if n.endswith("@fill") or n=="base"}
    out["all_returns"] = dict()
    for name in ("ref_local","ref_project"):
        for h,j in jobs.items():
            r = rows[h]
            key,new = oracle_read(j,raw["rows"][h]["slots"],labels[h],SLOTS,name=="ref_local")
            b = r["methods"]["base"]
            v = new if key else b["value"]
            r["methods"][name] = dict(b,key=key,value=v,correct=success(v,j["s"]),verified=bool(key))
        out["all_returns"][name] = counter_summary(clips,assembly,maintenance,pilot,name)
    save(root/"extra_detail.json",rows)
    save(root/"controls.json",out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("--native",action="store_true")
    results=run(**vars(p.parse_args()))
    for n,r in results["readers"].items():
        m=r["maintenance"]
        print(n, r["used"], r["verified"], r["hit_position"], *(m[x] for x in ("hit","wrong","abstain","joint")))
