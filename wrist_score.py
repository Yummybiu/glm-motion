"""Paired wrist benchmark. Lock raw decisions before opening the key, score by source."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from motion_pool import check, digest, load, write
from wrist_glm import decode, signature, unpack
from wrist_palette import SWAPS

BASE = ("skeleton","flow","appearance","mask","pose")
METHODS = ("elbow","length","previous","translation","skeleton","flow","fallback","color","appearance")


def choice(s):
    return None if s is None or s==0 else int(s>0)


def sign(s):
    return 0 if s is None or s==0 else 1 if s>0 else -1


def assignment(scores, paired=False):
    if paired:
        d=(scores[0] or 0)-(scores[1] or 0)
        return [choice(d),choice(-d)]
    return [choice(x) for x in scores]


def align(values,swap,person=0,field="margin"):
    return [values[i^person][field]*(-1 if swap else 1) for i in (0,1)]


def ensemble(scores,components):
    result={"cv":[],"add":[],"gate":[]}
    for i in (0,1):
        delta=sum(sign(scores[k][i]) for k in components)
        extra=sign(scores["glm"][i])
        tie=sign(scores["skeleton"][i])
        result["cv"].append(delta or tie)
        result["add"].append(delta+extra or tie)
        result["gate"].append(extra if abs(delta)<=1 else delta)
    return result


def score_job(work,extra=False):
    stem="palette" if extra else "wrists"
    archive=work/(stem+".zip")
    spec,_=unpack(archive)
    result=load(work/(stem+".json"))
    sig=signature(archive)
    check(all(result["meta"][k]==v for k,v in sig.items()))
    check(set(result["rows"])==set(spec))
    modes=["rgb"] if extra else ["rgb","points"]
    info={n:result["engine"][n] for n in ("gpu","model","torch","attention","transformers")}
    info.update(batch=result["meta"]["batch"],peak_mib=result["peak_mib"])
    for n,mode in enumerate(modes):
        logs=[l for l in result["logs"] if l["mode"]==mode]
        check(sorted(l["key"] for l in logs)==sorted(spec))
        c=Counter()
        for key,v in result["rows"].items():
            check(set(v)==set(modes))
            r=v[mode]
            check(r["prompts"]==v["rgb"]["prompts"] and len(set(r["prompts"]))==4)
            check(r["images"]==spec[key]["pics"][n::2])
            check(r["decoded"]==decode(r["raw"]))
            c.update(dict(stable=sum(d["stable"] for d in r["decoded"]),
                same_a=sum(d["first"]<0 and d["reverse"]>0 for d in r["decoded"]),
                same_b=sum(d["first"]>0 and d["reverse"]<0 for d in r["decoded"]),
                tied=sum(d["first"]==0 or d["reverse"]==0 for d in r["decoded"]),
                valid_token=sum(x in result["engine"]["labels"] for x in r["top"])))
        info[mode]=dict(c, trials=len(logs),prompts=4*len(logs),vision_per_prompt=392,
                        seconds=round(sum(x["seconds"] for x in logs),3))
    return result["rows"],info


def color_check(work,refs,answers):
    meta=load(work/"palette_map.json")
    check(meta["code"]==digest(Path(__file__).with_name("wrist_palette.py")))
    check(meta["source"]==digest(work/"views.json") and meta["archive"]==digest(work/"palette.zip"))
    raw,log=score_job(work,True)
    check(len(raw)==len(refs)*3 and set(meta["keys"])==set(refs))
    for k,entry in meta["keys"].items():
        check(len(entry)==3)
        row=answers[k]
        for src,(p,w),label in zip(entry,SWAPS,("person","wrist","both")):
            check(src["swap"]==refs[k]["swap"]^w and src["person"]==p)
            row[label]=align(raw[src["h"]]["rgb"]["decoded"],src["swap"],p)
        row["avg"]=np.mean([row[m] for m in ("glm","person","wrist","both")],0).tolist()
    return log


def prepare(work,extra=True):
    views=load(work/"views.json")
    check(views["inputs"]==digest(work/"tasks.json") and views["archive"]==digest(work/"wrists.zip"))
    check(views["code"]==digest(Path(__file__).with_name("wrist_views.py")))
    cv=load(work/"cv.json")
    check(cv["source"]==views["inputs"] and cv["code"]==digest(Path(__file__).with_name("wrist_cv.py")))
    rows,log=score_job(work)
    check(set(views["keys"])==set(cv["rows"])==set(load(work/"tasks.json")))
    check(set(rows)=={v["h"] for v in views["keys"].values()})
    tools=("pose","mask","dense")
    for name in tools:
        meta=load(work/(name+"_meta.json"))
        check(meta["inputs"]==views["inputs"])
        check(meta["code"]==digest(Path(__file__).with_name("wrist_dense.py" if name=="dense" else "wrist_tools.py")))
    answers={}
    timings=Counter()
    for k,v in views["keys"].items():
        x=rows[v["h"]]
        row={n:cv["rows"][k][n] for n in METHODS}
        for tool in tools:
            a=load(work/tool/(k+".json"))
            name="raft" if tool=="dense" else tool
            row[name]=a[name]
            timings[name]+=a["seconds"]
        rgb=x["rgb"]["decoded"]
        row.update(glm=align(rgb,v["swap"]),dots=align(x["points"]["decoded"],v["swap"]),
                   first=align(rgb,v["swap"],field="first"),reverse=align(rgb,v["swap"],field="reverse"),
                   left_right=[-1,1],right_left=[1,-1])
        row.update(ensemble(row,BASE))
        row.update({"dense_"+n:s for n,s in ensemble(row,("skeleton","raft","appearance","mask","pose")).items()})
        answers[k]=row
    engine=dict(primary=log,tool_seconds={k:round(s,3) for k,s in timings.items()})
    if extra:
        engine["extra"]=color_check(work,views["keys"],answers)
    for r in answers.values():
        check(all(len(s)==2 and all(x is None or math.isfinite(x) for x in s) for s in r.values()))
    write(work/("decisions.json" if extra else "primary.json"),answers,True)
    return answers,engine


def outcome(x,gold):
    check(sorted(gold)==[0,1])
    n=sum(i==j for i,j in zip(x,gold))
    return "missing" if None in x else "both" if n==2 else "same" if n==1 else "swapped"


def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,x) for x in range(min(w,l)+1))/2**n)


def stats(pred,truth,ids):
    result=Counter(both=0,missing=0,same=0,swapped=0,individual=0,available=0)
    for k in ids:
        x=pred[k]
        result[outcome(x,truth[k])]+=1
        result["individual"]+=sum(a==b for a,b in zip(x,truth[k]))
        result["available"]+=sum(a is not None for a in x)
    check(sum(result[t] for t in ("both","missing","same","swapped"))==len(ids))
    return dict(result)


def compare(a,b,truth,ids):
    w=sum(a[k]==truth[k] and b[k]!=truth[k] for k in ids)
    l=sum(b[k]==truth[k] and a[k]!=truth[k] for k in ids)
    return dict(w=w,l=l,net=w-l,p=exact(w,l),different=sum(a[k]!=b[k] for k in ids))


def summarize(answers,truth,ids,paired=False):
    names=tuple(next(iter(answers.values())))
    pred={n:{k:assignment(answers[k][n],paired) for k in ids} for n in names}
    counts={n:stats(pred[n],truth,ids) for n in names}
    targets=[("glm",v) for v in ("dots","elbow","skeleton","translation","mask","flow","raft",
                                  "appearance","pose","cv","dense_cv","left_right")]
    for prefix in ("","dense_"):
        for name in ("add","gate"):
            targets.append((prefix+name,prefix+"cv"))
    if "avg" in names:
        targets.extend([("avg","glm"),("avg","cv"),("avg","dense_cv")])
    pairs={a+"_vs_"+b:compare(pred[a],pred[b],truth,ids) for a,b in targets}
    special={}
    if "avg" in names:
        palettes=("glm","wrist","person","both")
        special["all_correct"]=sum(all(pred[m][k]==truth[k] for m in palettes) for k in ids)
        special["invariant"]=sum(len({tuple(pred[m][k]) for m in palettes})==1 for k in ids)
        for m in palettes[1:]:
            special["changed_"+m]=sum(pred["glm"][k]!=pred[m][k] for k in ids)
    any_base=BASE+("raft","translation","previous","length","elbow","color","fallback","cv","dense_cv")
    gained=[k for k in ids if pred["glm"][k]==truth[k] and all(pred[m][k]!=truth[k] for m in any_base)]
    special.update(exclusive=len(gained),exclusive_without_dots=sum(pred["dots"][k]!=truth[k] for k in gained))
    return dict(n=len(ids),counts=counts,pairs=pairs,sensitivity=special)


def grade(work,out,extra=True):
    decisions,engine=prepare(work,extra)
    meta=load(work/"frozen.json")
    check(all(digest(work/(name+".json"))==h for name,h in meta["hashes"].items()))
    check(meta["builder"]==digest(Path(__file__).with_name("wrist_candidates.py")))
    check(meta["selector"]==digest(Path(__file__).with_name("wrist_select.py")))
    golden=load(work/"gold.json")
    index=load(work/"index.json")
    check(set(index)==set(golden) and set(index.values())==set(decisions) and len(index)==len(decisions))
    truth={index[k]:g["labels"] for k,g in golden.items()}
    strata={"all":set(truth)}
    for k,g in golden.items():
        for tag in (g["kind"],"clean" if g["clean"] else "archive"):
            strata.setdefault(tag,set()).add(index[k])
    strata["segmented"]={k for k in truth if None not in decisions[k]["mask"]}
    strata["flow_ok"]={k for k in truth if None not in decisions[k]["flow"]}
    results={}
    for tag,ids in strata.items():
        results[tag]={}
        for two in (False,True):
            r=summarize(decisions,truth,ids,two)
            if tag!="all":
                r["counts"]={n:c["both"] for n,c in r["counts"].items()}
                r["pairs"]={k:v for k,v in r["pairs"].items() if k in
                    ("glm_vs_dots","glm_vs_cv","glm_vs_dense_cv","add_vs_cv","dense_add_vs_dense_cv")}
            results[tag]["joint" if two else "independent"]=r
    payload=(json.dumps(dict(groups=results,engine=engine),sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
    if out.exists():
        check(out.read_bytes()==payload)
    else:
        out.write_bytes(payload)
    print(len(truth),"pairs",len(results),"strata",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--primary-only",action="store_false",dest="extra")
    grade(**vars(p.parse_args()))
