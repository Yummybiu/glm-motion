"""Diagnostic controls added after the initial model comparison. No weights or thresholds fitted."""
import argparse
import json
from pathlib import Path

import numpy as np

from motion_pool import check, digest, load, write
from wrist_audit import canonical
from wrist_cv import geometry
from wrist_numbers import format_points
from wrist_numeric_glm import decode, signature, unpack
from wrist_score import assignment, compare, ensemble, stats


def numeric(work, tasks):
    meta=load(work/"numbers_map.json")
    archive=work/"numbers.zip"
    views=load(work/"views.json")
    check(meta["code"]==digest(Path(__file__).with_name("wrist_numbers.py")))
    check(meta["source"]==digest(work/"views.json") and meta["archive"]==digest(archive))
    jobs,_=unpack(archive)
    result=load(work/"numbers.json")
    check(all(result["meta"][k]==v for k,v in signature(archive).items()))
    original=load(work/"wrists.json")
    check(set(jobs)==set(result["rows"])=={v["h"] for v in meta["keys"].values()})
    for field in ("model","config","template","transformers","torch","attention","gpu"):
        check(result["engine"][field]==original["engine"][field])
    choices={}
    for k,t in tasks.items():
        m=meta["keys"][k]
        j=jobs[m["h"]]
        v=views["keys"][k]
        check(j["numbers"]==format_points(t,m["swap"]) and m["swap"]==v["swap"])
        rec=result["rows"][m["h"]]
        check(rec["rgb"]["prompts"]==rec["points"]["prompts"] and len(set(rec["rgb"]["prompts"]))==4)
        opts={}
        for mode,name in (("rgb","numeric"),("points","num_dots")):
            r=rec[mode]
            check(r["decoded"]==decode(r["raw"]))
            check(r["images"]==original["rows"][v["h"]][mode]["images"])
            opts[name]=canonical(r["raw"],m["swap"]).tolist()
        opts["rounded"]=geometry({n:np.rint(t[n]) for n in ("prior","current","candidates")})["skeleton"]
        choices[k]=opts
    timing={}
    for mode in ("rgb","points"):
        logs=[r for r in result["logs"] if r["mode"]==mode]
        check(sorted(x["key"] for x in logs)==sorted(jobs))
        timing[mode]=dict(seconds=round(sum(x["seconds"] for x in logs),3),prompts=4*len(logs))
    write(work/"numeric_decisions.json",choices,True)
    return choices,timing


def substitutions(rows,components,pivot):
    out={}
    for k,r in rows.items():
        alt=dict(glm=r["glm"],dots=r["dots"],position=[-1,1],left=[-1,-1],right=[1,1],
                 pose=r["pose"],mask=r["mask"],geometry=r[pivot])
        if "numeric" in r:
            alt.update(numeric=r["numeric"],num_dots=r["num_dots"])
        s=dict(r,skeleton=r[pivot])
        a={n:ensemble(dict(s,glm=vote),components)["add"] for n,vote in alt.items()}
        a["base"]=ensemble(s,components)["cv"]
        out[k]=a
    return out


def evaluate(rows,labels,joint):
    result={}
    preds={n:{k:assignment(r[n],joint) for k,r in rows.items()} for n in next(iter(rows.values()))}
    def recovered(pred):
        return {k for k in labels if pred[k]==labels[k] and preds["base"][k]!=labels[k]}
    for name,p in preds.items():
        counts=stats(p,labels,labels)
        comp=compare(p,preds["base"],labels,labels)
        result[name]=dict(both=counts["both"],**comp,also_glm_recoveries=len(recovered(p)&recovered(preds["glm"])))
    return result


def run(work,out):
    main=load(work/"decisions.json")
    still=load(work/"still_decisions.json")
    tasks=load(work/"tasks.json")
    nums,log=numeric(work,tasks)
    mix={k:dict(**main[k],**nums[k]) for k in main}
    votes={
        "two":substitutions(mix,("skeleton","flow","appearance","mask","pose"),"skeleton"),
        "dense":substitutions(mix,("skeleton","raft","appearance","mask","pose"),"skeleton"),
        "single":substitutions(still,("shape","mask","pose"),"shape")}
    for k in main:
        check(votes["two"][k]["glm"]==main[k]["add"])
        check(votes["dense"][k]["glm"]==main[k]["dense_add"])
        check(votes["single"][k]["glm"]==still[k]["add"])
    ix=load(work/"index.json")
    labels={ix[k]:g["labels"] for k,g in load(work/"gold.json").items()}
    data=dict(timing=log)
    for joint in (False,True):
        pred={n:{k:assignment(r[n],joint) for k,r in mix.items()}
              for n in ("numeric","num_dots","glm","skeleton","rounded","dense_cv")}
        results={n:stats(p,labels,labels) for n,p in pred.items()}
        pairs={n:compare(pred["numeric"],p,labels,labels) for n,p in pred.items() if n!="numeric"}
        subs={n:evaluate(v,labels,joint) for n,v in votes.items()}
        data["joint" if joint else "independent"]=dict(counts=results,numeric_vs=pairs,votes=subs)
    payload=(json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
    if out.exists():
        check(out.read_bytes()==payload)
    else:
        out.write_bytes(payload)
    print("numeric and vote controls verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
