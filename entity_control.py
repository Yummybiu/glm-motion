"""Local reference assignment and paired scoring. Never send event keys to inference."""
import argparse
from pathlib import Path
import numpy as np
from contact_track import read, require, save
from entity_glm import sha, unpack
from entity_plan import PILOT, lock
from entity_reference import MODES, metadata
from entity_score import (GROUPS, compare, ids_for, point_table, semantic,
                          subset, task, transition, verify)


def assignment(jobs,owners):
    by_frame={}
    for h,r in jobs.items():
        center=r["frames"][0]
        require(by_frame.setdefault(center,owners[h])==owners[h])
    donors={}
    for a,p in sorted(by_frame.items()):
        choices=[b for b,q in by_frame.items() if q!=p and q not in PILOT]
        require(choices)
        donors[a]=min(choices,key=lambda b:sha((a+b).encode()))
    return donors


def prepare(root):
    lock(root)
    jobs,_=unpack(root/"input.zip")
    owners=ids_for(read(root/"key.json")["events"])
    require(set(jobs)==set(owners))
    refs=assignment(jobs,owners)
    save(root/"refs.json",refs)
    print(len(refs),len(set(refs.values())))


def difference(active,scores,classes,n):
    # Denominator includes ambiguous points. Truth is not needed for these changes.
    changes=[abs(scores[i]["kind"]-scores[i][n]) for i in active]
    return dict(total=len(active),changed_class=sum(classes[i]["kind"]!=classes[i][n] for i in active),
                changed_pass=sum((scores[i]["kind"]>0)!=(scores[i][n]>0) for i in active),
                mean_absolute_change=round(float(np.mean(changes)),5))


def score(root,prior):
    events,jobs,marks,labels,_,base=verify(root,prior)
    owners=ids_for(events)
    refs=read(root/"refs.json")
    require(refs==assignment(jobs,owners))
    ref=read(root/"ref_out.json")
    first=read(root/"kind.json")
    meta=ref["meta"]
    require(all(meta[k]==v for k,v in metadata(root/"input.zip",root/"refs.json").items()))
    require(all(meta[k]==first["meta"][k] for k in ("archive","tokens","box","prompts")))
    fields=("gpu","attention","template","config","model","torch","transformers")
    require(all(ref["model"][k]==first["model"][k] for k in fields))
    require(set(jobs)==set(ref["rows"]) and all(set(r)==set(MODES) for r in ref["rows"].values()))
    require(set(x["mode"] for x in ref["logs"])==set(MODES))
    summary=dict(centers=len(refs),donors=len(set(refs.values())),peak_mib=ref["peak"],runs={})
    scores={}
    classes={}
    box=meta["box"]
    for h in jobs:
        scores[h]={k:base[h][k] for k in ("cv","kind")}
        classes[h]={"kind":semantic(first["rows"][h]["point"],box)[1]}
        for m in MODES:
            scores[h][m],classes[h][m]=semantic(ref["rows"][h][m],box)
    for m in MODES:
        rows=[x for x in ref["logs"] if x["mode"]==m]
        require(all(x["visual"]==352 and x["seconds"]>0 for x in rows))
        require(sum(x["n"] for x in rows)==len(jobs))
        tokens=[t for v in ref["rows"].values() for t in v[m]["top"]]
        summary["runs"][m]=dict(reads=len(tokens),seconds=round(sum(x["seconds"] for x in rows),2),
                box=sum(t[0]==box for t in tokens),
                allowed=sum(t[int(t[0]==box)] in meta["tokens"] for t in tokens))
    summary["identical_rows"]=sum(ref["rows"][h]["repeat"]==first["rows"][h]["point"] for h in jobs)
    for tag,drop in GROUPS.items():
        ev=subset(events,drop)
        active=ids_for(ev)
        tab=point_table(active,jobs,marks,scores)
        out=dict(operators=tab["people"],labels=tab["labels"])
        for m in ("kind",*MODES):
            r=tab["methods"][m]
            out[m]={k:r[k] for k in ("tp","tn","correct","balanced","ranking","by_type","mixed_both")}
            out[m]["change"]=difference(active,scores,classes,m)
            out[m]["control_vs_original"]=compare(active,marks,scores,m,"kind")
        for veto in (False,True):
            agg,trace,q=task(ev,marks,labels,scores,"cv",veto)
            for m in ("kind",*MODES):
                a=agg[m]
                r={k:a.get(k,0) for k in ("hit","wrong","abstain","joint","assembly_all_sites",
                                          "fills","filled_by","point_hit","dependent")}
                r["changed_fills"]=sum(trace[m][h]["id"]!=trace["kind"][h]["id"] for h in ev)
                r["vs_original"]=transition(q["kind"],q[m])
                out[m]["veto" if veto else "fill"]=r
        summary[tag]=out
    save(root/"reference_counts.json",summary)
    save(root/"reference_detail.json",dict(scores=scores,classes=classes))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--prior",type=Path)
    args=p.parse_args()
    if args.prior is None:
        prepare(args.root)
    else:
        print(score(args.root,args.prior)["identical_rows"],"repeat rows identical")
