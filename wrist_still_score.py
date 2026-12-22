"""One-view diagnostic with the same candidate pixels and independent target prompts."""
import argparse
import json
from pathlib import Path

from motion_pool import check, digest, load, write
from wrist_score import align, assignment, compare, ensemble, stats
from wrist_single import signature, unpack, decode
from wrist_still import geometry


def predict(work):
    meta=load(work/"still_map.json")
    archive=work/"still.zip"
    check(meta["archive"]==digest(archive) and meta["source"]==digest(work/"views.json"))
    jobs,_=unpack(archive)
    result=load(work/"still.json")
    check(all(result["meta"][k]==v for k,v in signature(archive).items()))
    check(set(result["rows"])==set(jobs)=={v["h"] for v in meta["keys"].values()})
    prev=load(work/"views.json")
    original=load(work/"wrists.json")["rows"]
    pose=load(work/"still_pose.json")
    looks=load(work/"still_looks.json")
    check(pose["code"]==looks["code"]==digest(Path(__file__).with_name("wrist_still.py")))
    check(pose["inputs"]==looks["inputs"]==prev["inputs"]==digest(work/"tasks.json"))
    check(load(work/"mask_meta.json")["inputs"]==prev["inputs"])
    cv=load(work/"cv.json")["rows"]
    answers={}
    for k,q in load(work/"tasks.json").items():
        v=meta["keys"][k]
        rec=result["rows"][v["h"]]
        check(prev["keys"][k]["swap"]==v["swap"])
        two=original[prev["keys"][k]["h"]]
        row=geometry(q["current"],q["candidates"])
        for mode,field in (("rgb","glm"),("points","dots")):
            d=rec[mode]
            check(d["decoded"]==decode(d["raw"]) and d["prompts"]==rec["rgb"]["prompts"])
            check(d["images"]==two[mode]["images"][1:] and len(d["images"])==1)
            row[field]=align(d["decoded"],v["swap"])
        row.update(elbow=cv[k]["elbow"],mask=load(work/"mask"/(k+".json"))["mask"],
                   pose=pose["rows"][k]["pose"],**looks["rows"][k])
        row.update(ensemble(dict(row,skeleton=row["shape"]),("shape","mask","pose")))
        answers[k]=row
    write(work/"still_decisions.json",answers,True)
    timing={}
    for mode in ("rgb","points"):
        runs=[r for r in result["logs"] if r["mode"]==mode]
        check(sorted(x["key"] for x in runs)==sorted(jobs))
        timing[mode]=dict(seconds=round(sum(x["seconds"] for x in runs),3),prompts=4*len(runs),
                          vision_per_prompt=196)
    return answers,timing


def grade(work,out):
    answers,timing=predict(work)
    gold=load(work/"gold.json")
    index=load(work/"index.json")
    labels={index[k]:g["labels"] for k,g in gold.items()}
    check(set(labels)==set(answers))
    previous=load(work/"decisions.json")
    groups={"all":set(labels)}
    for k,g in gold.items():
        for tag in (g["kind"],"clean" if g["clean"] else "archive"):
            groups.setdefault(tag,set()).add(index[k])
    report={}
    for tag,keys in groups.items():
        report[tag]={}
        for joint in (False,True):
            pred={name:{k:assignment(answers[k][name],joint) for k in keys}
                  for name in next(iter(answers.values()))}
            pred["prior_glm"]={k:assignment(previous[k]["glm"],joint) for k in keys}
            methods={m:stats(p,labels,keys) for m,p in pred.items()}
            pairs={a+"_vs_"+b:compare(pred[a],pred[b],labels,keys) for a,b in (
                ("glm","shape"),("glm","pose"),("glm","cv"),("glm","dots"),("prior_glm","glm"),
                ("add","cv"),("gate","cv"))}
            if tag!="all":
                methods={m:r["both"] for m,r in methods.items()}
                pairs={m:r for m,r in pairs.items() if m in ("glm_vs_cv","add_vs_cv")}
            report[tag]["joint" if joint else "independent"]=dict(n=len(keys),counts=methods,pairs=pairs)
    raw=(json.dumps(dict(groups=report,timing=timing),indent=1,sort_keys=True,allow_nan=False)+"\n").encode()
    if out.exists():
        check(out.read_bytes()==raw)
    else:
        out.write_bytes(raw)
    print("single frame",len(labels),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("work","out"):
        p.add_argument(k,type=Path)
    grade(**vars(p.parse_args()))
