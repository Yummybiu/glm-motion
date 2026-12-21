"""Paired no-fit audit. Only this side reads procedure truth and auxiliary point labels."""
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from zipfile import ZipFile
from io import BytesIO
import json
import numpy as np
from PIL import Image

from contact_track import read, save, require, pink
from contact_anchor import skin
from couple_cv import windows, location, handcue
from couple_inputs import hands_by_frame
from couple_plan import sha_digest
from evidence_glm import sha
from pivot_score import grade, totals
from pivot_tasks import ORDER

SPLITS = ("assembly", "maintenance")


def decode(row, flip):
    """A-B and B-A after swapping letter names. Return original candidate index or None."""
    a, b = row["gap"]
    require(np.isfinite([a, b]).all())
    def label(x):
        return None if x == 0 else int(x < 0) ^ int(flip)
    return dict(pick=label(a-b), first=label(a), swapped=label(-b),
                margin=round(float((a-b)*(-1 if flip else 1)/2), 6))


def verified(root, name, key, marks, proposals):
    spec = read(root/(name+"_map.json"))
    res = read(root/(name+"_out.json"))
    archive = root/(name+".zip")
    require(spec["digest"] == sha(archive.read_bytes()) == res["meta"]["archive"])
    require(res["meta"]["code"] == sha(Path(__file__).with_name("couple_glm.py").read_bytes()))
    require(res["meta"]["engine"] == sha(Path(__file__).with_name("evidence_glm.py").read_bytes()))
    with ZipFile(archive) as z:
        jobs = json.loads(z.read("jobs.json"))
    require(set(jobs) == set(res["rows"]) == {t["id"] for r in spec["rows"].values() for t in r.values()})
    total = 0
    decoded = defaultdict(dict)
    with ZipFile(root/"frames.zip") as z:
        hashed = {x[:-4]:sha(z.read(x)) for x in z.namelist()}
    for h,r in key.items():
        cv, m = proposals[h], marks[h]
        if name == "auto":
            opts = {k:[v["p"] for v in cv[k]["candidates"]] for k in ("rgb","hands")}
            if cv["rgb"]["candidates"]:
                c = cv["rgb"]["candidates"][0]
                opts["ends"] = [c["p"], c["q"]]
        else:
            opts = {}
            if m["role"] and m["p_grade"] == 2:
                for u in ("role","brace","nut","color"):
                    q = "q" if u in ("role","brace") else "other"
                    if m[q] and (q != "q" or m["q_grade"] == 2):
                        opts[u] = [m["p"], m[q]]
        require({x for x,y in opts.items() if len(y)==2} == set(spec["rows"].get(h, {})))
        for task, info in spec["rows"].get(h, {}).items():
            j = jobs[info["id"]]
            pts = opts[task][::-1] if info["flip"] else opts[task]
            kind = dict(rgb="nut", hands="nut", ends="role").get(task, task)
            require(j["kind"] == kind and pts == j["points"] and j["frames"] == [hashed[i] for i in r["frames"]])
            require(info["id"] == sha_digest(dict(kind=kind,points=pts,frames=r["frames"])))
            z = res["rows"][info["id"]]
            require(set(z) == {"movie","still"})
            decoded[h][task] = {mode:decode(z[mode], info["flip"]) for mode in z}
            total += 1
    logs = res["logs"]
    require(sum(x["n"] for x in logs) == len(jobs)*2)
    top = [v for r in res["rows"].values() for x in r.values() for v in x["top"]]
    meta = dict(unique=len(jobs), referenced=total, forwards=len(top),
                top_ab=sum(t in res["model"]["labels"] for t in top), peak=res["peak_mib"],
                seconds=round(sum(x["seconds"] for x in logs),2), visual=sorted(set(x["visual"] for x in logs)))
    require(len(top) == len(jobs)*4)
    return decoded, meta


def within(p, q, threshold=15):
    return p is not None and q is not None and np.linalg.norm(np.subtract(p,q)) <= threshold


def correct(pair, m, metric, radius=15):
    return int(pair is not None and all(within(pair[t], m[t], radius) for t in metric))


def usable(m, metric, strict):
    return all(m[k+"_grade"] >= (2 if strict else 1) and m[k] for k in metric) and (not strict or m["role"])


def delta(u, v):
    require(len(u) == len(v))
    return dict(gain=sum(int(not a and b) for a,b in zip(u,v)),
                loss=sum(int(a and not b) for a,b in zip(u,v)))


def method_set(cv, choices):
    methods = {}
    for tag in ("rgb","hands"):
        r = cv[tag]
        for name in ("p","q"):
            methods[tag+"_"+name] = (r if r[name] is not None else None, name)
        methods[tag+"_direct"] = r["visible"], "both"
        items = r["candidates"]
        first = items[0] if items else None
        methods[tag+"_pair"] = first, "both"
        methods[tag+"_nut_read"] = first, "p"
        methods[tag+"_head_read"] = first, "q"
        for mode in ("movie","still"):
            pick = choices[tag][mode]["pick"] if len(items)==2 else None
            methods[tag+"_"+mode] = (items[pick] if pick is not None else first), "both"
    return methods


def rank_cues(images, pts, fingers, motion):
    """Measure colour, raw motion, local contact and two-finger contact at identical points."""
    im = images[1]
    masks = {"color":pink(im), "motion":motion, "contact":skin(im)}
    cues = defaultdict(list)
    for p in pts:
        y,x = np.ogrid[:315,:560]
        d = (x-p[0])**2+(y-p[1])**2
        for name, a in masks.items():
            ok = ((d >= 7**2)&(d < 23**2)) if name=="contact" else (d <= 11**2)
            cues[name].append(float(a[ok].mean()))
        cues["pinch"].append(float(handcue(p,fingers).max()))
    cues["rgb"] = [.75*c+.25*v for c,v in zip(cues["contact"],cues["motion"])]
    cues["hands"] = [.5*c+.5*f for c,f in zip(cues["rgb"],cues["pinch"])]
    return {k:None if a==b else int(b>a) for k,(a,b) in cues.items()}


def position(values, stages):
    flags = [int(v not in (None,0) and (v>0) == (s in ("15","17"))) for s,v in zip(stages,values)]
    out = dict(correct=sum(flags), all_ok=int(all(flags)),
               missing=sum(v in (None,0) for v in values),
               front=sum(u for s,u in zip(stages,flags) if s in ("15","17")))
    if len(values)==4:
        z = grade(values)
        out.update({k:z[k] for k in ("hit","wrong","abstain","joint","reverse")})
    return out


def pos_summary(records, methods, split):
    grouped = defaultdict(dict)
    for r in records:
        grouped[r["k"]][r["s"]] = r
    stages = list(ORDER) if split=="maintenance" else ["15","18"]
    require(all(set(t) == set(stages) for t in grouped.values()))
    report = {}
    for frame_ref in ("auto","given"):
        out, flags = {}, {}
        for k in methods:
            rows=[position([z[s]["values"][frame_ref][k] for s in stages],stages) for z in grouped.values()]
            out[k]=totals(rows)
            flags[k]=[r["joint" if split=="maintenance" else "all_ok"] for r in rows]
        report[frame_ref] = out
        pairs = {}
        for tag in ("rgb","hands"):
            for candidate, baseline in (("pair","q"),("pair","p"),("direct","q"),("movie","pair"),("still","pair")):
                pairs[tag+"_"+candidate+"_vs_"+baseline] = delta(flags[tag+"_"+baseline],flags[tag+"_"+candidate])
        report[frame_ref+"_paired"] = pairs
    return report


def localization(records, strict=False, rad=15):
    report = {}
    for metric in ("p","q","pq"):
        cases = [r for r in records if usable(r["mark"],metric,strict)]
        scores, flags = {}, {}
        for tag in ("rgb","hands"):
            for suffix in ("p","q","direct","pair","movie","still"):
                if suffix in ("p","q") and metric != suffix:
                    continue
                method = tag+"_"+suffix
                flags[method]=[correct(r["method"][method],r["mark"],metric,rad) for r in cases]
                scores[method] = sum(flags[method])
            can = [any(correct(a,r["mark"],metric,rad) for a in r["cv"][tag]["candidates"]) for r in cases]
            scores[tag+"_reachable"] = sum(can)
        pairs = {}
        for tag in ("rgb","hands"):
            for suffix in ("movie","still"):
                pairs[tag+"_"+suffix] = delta(flags[tag+"_pair"], flags[tag+"_"+suffix])
            if len(metric)==1:
                pairs[tag+"_vs_single"] = delta(flags[tag+"_"+metric],flags[tag+"_pair"])
        report[metric]=dict(n=len(cases),people=len({r["person"] for r in cases}),hits=scores,paired=pairs)
    return report


def routing(records, tag):
    rows = [r for r in records if tag in r["choices"]]
    agree = {x:sum(r["choices"][tag][x]["first"] == r["choices"][tag][x]["swapped"] is not None
                    for r in rows) for x in ("movie","still")}
    ties = {x:sum(r["choices"][tag][x]["pick"] is None for r in rows) for x in ("movie","still")}
    base = [r for r in rows if usable(r["mark"],"p",True)]
    single = [r for r in base if sum(correct(a,r["mark"],"p") for a in r["cv"][tag]["candidates"])==1]
    picks = {}
    for suffix in ("pair","movie","still"):
        picks[suffix] = sum(correct(r["method"][tag+"_"+suffix],r["mark"],"p") for r in single)
    return dict(n=len(rows), agree=agree,ties=ties,strict=len(base),one_match=len(single),hits=picks,
                switched=sum(r["choices"][tag]["movie"]["pick"]==1 for r in rows))


def role_summary(cases, task):
    rows = [r for r in cases if task in r["review"]]
    group = "q" if task=="role" else "other"
    scores = {}
    for name in ("color","motion","contact","pinch","rgb","hands"):
        scores[name]=[int(r["cues"][group][name]==0) for r in rows]
    results = {}
    for mode in ("movie","still"):
        target = [r["review"][task][mode] for r in rows]
        scores[mode] = [int(v["pick"] == 0) for v in target]
        results[mode]=dict(first=sum(v["first"]==0 for v in target),
                           swapped=sum(v["swapped"]==0 for v in target),
                           both=sum(v["first"]==v["swapped"]==0 for v in target),
                           agree=sum(v["first"]==v["swapped"] is not None for v in target),
                           ties=sum(v["pick"] is None for v in target))
        if task == "role":
            opposite=[r["review"]["brace"][mode] for r in rows]
            results[mode].update(brace=sum(v["pick"]==1 for v in opposite),
                                 joint=sum(a["pick"]==0 and b["pick"]==1 for a,b in zip(target,opposite)))
        else:
            results[mode]["color_prompt_on_action"]=sum(r["review"]["color"][mode]["pick"]==0 for r in rows)
    return dict(n=len(rows), people=len({r["person"] for r in rows}), hits={k:sum(v) for k,v in scores.items()},
                glm_vs={k:delta(v,scores["movie"]) for k,v in scores.items() if k!="movie"}, orders=results)


def summary(records,split):
    all_methods = list(records[0]["method"])
    clips = {r["k"]:r["same_order"] for r in records}
    result = dict(n=len(records),people=len({r["person"] for r in records}), same=sum(clips.values()),
                  visible_axis=sum(r["mark"]["axis"] is not None for r in records),
                  automatic_axis=sum(r["cv"]["axis"] is not None for r in records),
                  points={f"{quality}_{rad}":localization(records,quality=="clear",rad)
                          for quality in ("clear","inclusive") for rad in (10,15,20)},
                  locations=pos_summary(records,all_methods,split),
                  routing={tag:routing(records,tag) for tag in ("rgb","hands")},
                  ends=role_summary(records,"role"), other=role_summary(records,"nut"),
                  near=role_summary([r for r in records if r["mark"]["near"]],"nut"),
                  touching=role_summary([r for r in records if r["mark"]["touch"]],"nut"))
    for tag in ("rgb","hands"):
        result[tag+"_extrapolated"]=sum(bool(r["method"][tag+"_pair"] and
                                            r["method"][tag+"_pair"]["extrapolated"]) for r in records)
    return result


def run(root, labels):
    import cv2
    cv2.setNumThreads(1)
    candidates=read(root/"candidates.json")
    cv=candidates["rows"]
    plan, key, marks = read(root/"plan.json")["pool"],read(root/"key.json"),read(root/"marks.json")
    require(set(cv) == set(key) == set(marks))
    for f, h in read(root/"reference.json").items():
        require(sha((root/f).read_bytes())==h)
    for f, field in [("couple_cv.py","cv"),("couple_inputs.py","code")]:
        require(sha(Path(__file__).with_name(f).read_bytes())==candidates["meta"][field])
    for f, field in [("key.json","key"),("plan.json","plan"),("frames.zip","inputs")]:
        require(sha((root/f).read_bytes())==candidates["meta"][field])
    auto, a_meta = verified(root,"auto",key,marks,cv)
    review, r_meta = verified(root,"review",key,marks,cv)
    rows = {}
    with ZipFile(root/"frames.zip") as z:
        for h,r in key.items():
            c, m, k = cv[h],marks[h],r["k"]
            ex = plan[k]
            events = ex["events"]
            ts = events[r["s"]]["views"]
            require([sha((labels/k/"rgb"/f"{t:06d}.jpg").read_bytes()) for t in ts]==r["frames"])
            methods = method_set(c,auto[h])
            vals = {}
            for name,ref in [("auto",c["axis"]),("given",m["axis"])]:
                vals[name]={v:location(row,point,ref) for v,(row,point) in methods.items()}
            cues={}
            if review[h]:
                images = [np.asarray(Image.open(BytesIO(z.read(x+".png")))) for x in r["frames"]]
                motion = windows(images)
                hand = hands_by_frame(labels/k/"hands.csv",{ts[1]})[ts[1]]
                hand[(hand < 0).any(-1) | (hand >= [560,315]).any(-1)] = np.nan
                for t,task in (("q","role"),("other","nut")):
                    if task in review[h]:
                        cues[t]=rank_cues(images,[m["p"],m[t]],hand,motion)
            same = events["15"]["t"] < events["18"]["t"]
            if ex["split"] == "maintenance":
                same = same == (events["17"]["t"] < events["20"]["t"])
            rows[h]=dict(**r,split=ex["split"],person=ex["person"],earlier=ex["earlier_pair"],
                         mark=m,cv=c,method={n:v[0] for n,v in methods.items()},same_order=same,
                         values=vals,choices=auto[h],review=review[h],cues=cues)
    save(root/"detail.json",rows)
    public=dict(auto=a_meta,review=r_meta)
    prior = read(root/"prior.json")
    for name in SPLITS:
        group=[r for r in rows.values() if r["split"]==name]
        out=public[name]=summary(group,name)
        stale = {k:[t for e in rec["events"].values() for t in e["views"] if t in prior[k]]
                 for k,rec in plan.items() if rec["split"]==name}
        out["prior_frames"]=sum(map(len,stale.values()))
        repeated = {r["k"] for r in group if len(set(r["frames"]))!=3}
        for label,part in [("unpaired_before",[r for r in group if not r["earlier"]]),
                           ("distinct",[r for r in group if r["k"] not in repeated]),
                           ("unused_frames",[r for r in group if not stale[r["k"]]]),
                           ("same_order",[r for r in group if r["same_order"]]),
                           ("reverse_order",[r for r in group if not r["same_order"]])]:
            if not 0<len(part)<len(group):
                continue
            out[label] = dict(n=len(part), clear=localization(part,True),
                              auto=pos_summary(part,["rgb_q","rgb_p","rgb_pair","rgb_movie",
                                                     "rgb_direct","hands_q","hands_p","hands_pair",
                                                     "hands_movie","hands_direct","rgb_still","hands_still"],name)["auto"])
    all_rows = list(rows.values())
    public["role_diagnostic"] = {name:role_summary([r for r in all_rows if not sub or r["mark"][sub]],task)
                                 for name,sub,task in (("ends",None,"role"), ("other",None,"nut"),
                                                     ("near","near","nut"),("touching","touch","nut"))}
    save(root/"summary.json",public)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for item in ("root","labels"):
        parser.add_argument(item,type=Path)
    run(**vars(parser.parse_args()))
