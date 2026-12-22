"""Paired entity-membership and downstream audits. All annotation reads live on this side."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from contact_track import read, save, require
from couple_score import within, position
from entity_glm import MODES, unpack
from entity_kind import category
from entity_plan import index, grouping, lock, PILOT
from pivot_score import match
from pivot_tasks import ORDER
from reveal_cv import digest
from reveal_direct import unique
from reveal_plan import FIRST, SLOTS

FIXED = {"both":FIRST,"before":("before","before4"),"after":("after","after4")}
PRIMARY = ("cv","pink","resnet","fusion","shape","glm","blind","kind","kind_blind")
GROUPS = dict(all=(),rest=PILOT,without_four=(*PILOT,"14","22"))
TRUTH = ("rig","paper","loose","other","unknown")


def binary(row):
    a,b=row["gap"]
    require(len(row["top"])==2 and np.isfinite([a,b]).all())
    return dict(glm=(a-b)/2,positive=a,negative=-b,agreement=min(a,-b))


def semantic(row,box,force=None):
    require(len(row["scores"])==len(row["top"])==2)
    pairs=[x[int(t[0]==box) if force is None else force] for x,t in zip(row["scores"],row["top"])]
    require(np.shape(pairs)==(2,5) and np.isfinite(pairs).all())
    return category(*pairs)


def model_data(root, jobs, archive, name):
    x=read(root/(name+".json"))
    meta=x["meta"]
    require(meta["archive"]==archive)
    code={k:digest(Path(__file__).with_name(k+".py")) for k in ("entity_glm","evidence_glm","entity_kind")}
    if name=="glm":
        require(meta["code"]==code["entity_glm"] and meta["engine"]==code["evidence_glm"])
    else:
        require(meta["code"]==code)
    require(len(set(meta["prompts"]))==2 and set(jobs)==set(x["rows"]))
    require(all(set(r)==set(MODES) for r in x["rows"].values()))
    groups=grouping(jobs)
    require(all(all(x["rows"][k]["center"]==x["rows"][g[0]]["center"] for k in g) for g in groups))
    require(all(r["visual"]==352 and r["seconds"]>0 for r in x["logs"]))
    result=dict(peak_mib=x["peak"])
    require(set(r["mode"] for r in x["logs"])==set(MODES))
    for m in MODES:
        logs=[v for v in x["logs"] if v["mode"]==m]
        keys=list(jobs) if m=="point" else [g[0] for g in groups]
        require(sum(v["n"] for v in logs)==len(keys))
        top=[t for k in keys for t in x["rows"][k][m]["top"]]
        values=top if name=="glm" else [t[int(t[0]==meta["box"])] for t in top]
        result[m]=dict(inputs=len(keys),reads=len(values),seconds=round(sum(v["seconds"] for v in logs),2),
                       top_allowed=sum(v in meta["tokens"] for v in values),visual_per_read=352)
        if name=="kind":
            result[m]["box"]=sum(t[0]==meta["box"] for t in top)
    return x,result


def verify(root, prior):
    lock(root)
    frozen=read(root/"locked.json")
    key,jobs=index(prior)
    require(key==read(root/"key.json"))
    archive=frozen["input.zip"]
    actual,_=unpack(root/"input.zip")
    require(jobs==actual)
    past=read(prior/"locked.json")
    require(digest(prior/"visible.json")==past["visible.json"])
    labels=read(prior/"visible.json")
    require(set(labels)==set(key["events"]))
    cv=read(root/"cv_clean.json")
    shape=read(root/"shape.json")
    for name,method in (("entity_cv",cv),("entity_shape",shape)):
        require(method["meta"]["archive"]==archive and method["meta"]["code"]==
                digest(Path(__file__).with_name(name+".py")))
        require(set(method["rows"])==set(jobs))
    if "weights" in cv["meta"]:
        require(cv["meta"]["extractor"]==digest(Path(__file__).with_name("relay_cv.py")))
    glm,a=model_data(root,jobs,archive,"glm")
    kind,b=model_data(root,jobs,archive,"kind")
    fields=("model","gpu","torch","transformers","attention","template","config")
    require(all(glm["model"][k]==kind["model"][k] for k in fields))
    meta=dict(glm=a,kind=b,model={k:glm["model"][k] for k in fields[:5]},
              cv={k:v for k,v in cv["meta"].items() if k in ("cv2","cv_seconds","net_seconds")},
              shape_seconds=shape["meta"]["seconds"])
    scores={}
    for h in jobs:
        z,k=glm["rows"][h],kind["rows"][h]
        box=kind["meta"]["box"]
        d,_=semantic(k["point"],box)
        scores[h]=dict(cv["rows"][h],**shape["rows"][h],**binary(z["point"]),
            blind=binary(z["center"])["glm"],kind=d,kind_blind=semantic(k["center"],box)[0],
            kind_raw=semantic(k["point"],box,0)[0],kind_box=semantic(k["point"],box,1)[0])
        require(np.isfinite(list(scores[h].values())).all())
    marks=read(root/"marks.json")
    confusion=Counter()
    for h,k in kind["rows"].items():
        pred=semantic(k["point"],kind["meta"]["box"])[1]
        confusion[marks[h]+"_"+TRUTH[pred]]+=1
    meta["semantic_confusion"]=dict(confusion)
    return key["events"],jobs,marks,labels,meta,scores


def subset(events, drop):
    return {h:e for h,e in events.items() if e["person"] not in drop}


def ids_for(events, pool="all"):
    people={}
    for r in events.values():
        for m in SLOTS if pool=="all" else r["cv"]:
            for x in r["slots"][m]:
                require(people.setdefault(x["id"],r["person"])==r["person"])
    return people


def top(scores,k):
    require(0<=k<=len(scores) and all(np.isfinite(v) for v in scores.values()))
    return set(sorted(scores,key=lambda i:(-scores[i],i))[:k])


def classify(positive, negative, kept):
    tp,fp=len(positive & kept),len(negative & kept)
    tn,fn=len(negative)-fp,len(positive)-tp
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,correct=tp+tn,
                balanced=round((tp/len(positive)+tn/len(negative))/2,5) if positive and negative else None)


def auc(a,b):
    if not len(a) or not len(b):
        return None
    gaps=np.subtract.outer(a,b)
    return float(np.mean((gaps>0)+.5*(gaps==0)))


def point_table(owners,jobs,marks,scores):
    ids=list(owners)
    by_type={t:{i for i in ids if marks[i]==t} for t in TRUTH}
    yes=by_type["rig"]
    no=set(ids)-yes-by_type["unknown"]
    groups=grouping({i:jobs[i] for i in ids})
    pairs=[(p,n) for g in groups for p in g if p in yes for n in g if n in no]
    report=dict(distinct=len(ids),people=len(set(owners.values())),mixed=len(pairs),
                labels={k:len(v) for k,v in by_type.items()})
    tab={}
    methods=list(next(iter(scores.values())))
    k=sum(scores[i]["cv"]>0 for i in ids)
    report["cv_quota"]=k
    report["two_thirds"]=round(2*len(ids)/3)
    quotas=[("cv_matched",k),("share",report["two_thirds"])]
    if "kind" in methods:
        report["kind_quota"]=sum(scores[i]["kind"]>0 for i in ids)
        quotas.append(("kind_matched",report["kind_quota"]))
    for name in methods:
        s={i:scores[i][name] for i in ids}
        live={i for i in ids if s[i]>0}
        r=classify(yes,no,live)
        r.update(accepted=len(live),by_type={k:len(v&live) for k,v in by_type.items()},
            ranking=round(auc([s[i] for i in sorted(yes)],[s[i] for i in sorted(no)]),5) if yes and no else None,
            mixed_both=sum(p in live and n not in live for p,n in pairs),
            mixed_rank=sum(s[p]>s[n] for p,n in pairs),mixed_tie=sum(s[p]==s[n] for p,n in pairs))
        for field,count in quotas:
            taken=top(s,count)
            r[field]=dict(classify(yes,no,taken),unknown=len(taken&by_type["unknown"]))
        tab[name]=r
    report["methods"]=tab
    return report


def compare(owners,marks,scores,a,b):
    """Differences are paired within each person. Resample people, never individual points."""
    people=sorted(set(owners.values()))
    rows=defaultdict(list)
    for h,p in owners.items():
        if marks[h]!="unknown":
            rows[p].append(h)
    parts=[]
    for p in people:
        pos={i for i in rows[p] if marks[i]=="rig"}
        neg=set(rows[p])-pos
        c,d=[classify(pos,neg,{i for i in rows[p] if scores[i][k]>0}) for k in (a,b)]
        parts.append([len(pos),len(neg),d["tp"]-c["tp"],d["tn"]-c["tn"]])
    x=np.asarray(parts)
    counts=x[:,2]+x[:,3]
    d=np.random.default_rng(470).integers(len(parts),size=(6000,len(parts)))
    sums=x[d].sum(1)
    valid=sums[(sums[:,:2]>0).all(1)]
    ci=None
    if len(valid):
        vals=(valid[:,2]/valid[:,0]+valid[:,3]/valid[:,1])/2
        ci=np.round(np.quantile(vals,[.025,.975]),5).tolist()
    change=Counter()
    for i in owners:
        if marks[i]!="unknown":
            res=[(scores[i][name]>0)==(marks[i]=="rig") for name in (a,b)]
            change["same" if res[0]==res[1] else ("gain" if res[1] else "loss")]+=1
    # A cross-person positive/negative pair appears w_i * w_j times in each draw.
    # Keep ties at half credit. Reuse the exact same draws as for balanced accuracy.
    pos=[i for i in owners if marks[i]=="rig"]
    neg=[i for i in owners if marks[i] not in ("unknown","rig")]
    rank_ci=None
    if len(valid):
        def wins(name):
            g=np.subtract.outer([scores[i][name] for i in pos],[scores[i][name] for i in neg])
            return (g>0)+.5*(g==0)
        m=np.zeros((len(people),len(people)))
        ix={p:j for j,p in enumerate(people)}
        np.add.at(m,(np.array([ix[owners[i]] for i in pos])[:,None],
                     np.array([ix[owners[i]] for i in neg])),wins(b)-wins(a))
        w=np.zeros((len(d),len(parts)),dtype=int)
        np.add.at(w,(np.arange(len(d))[:,None],d),1)
        w=w[(sums[:,:2]>0).all(1)]
        delta=np.einsum("ij,ik,jk->i",w,w,m)/(valid[:,0]*valid[:,1])
        rank_ci=np.round(np.quantile(delta,[.025,.975]),5).tolist()
    return dict(point=dict(change),people=dict(gain=int(sum(counts>0)),loss=int(sum(counts<0)),
                tie=int(sum(counts==0))),balanced_delta_interval=ci,auc_delta_interval=rank_ci)


def path_for(event,policy):
    return event["cv"] if policy=="cv" else FIXED[policy]


def fuse(event,path,keep,veto=False):
    if event["base"] not in (None,0):
        return event["base"],None,None
    slots={m:[r for r in event["slots"][m] if veto or r["id"] in keep] for m in path}
    result=unique(path,slots)
    if not result or result[1]["id"] not in keep:
        return event["base"],None,None
    m,r=result
    return r["value"],m,r


def audit_row(h,event,policy,keep,marks,labels,veto):
    value,m,r=fuse(event,path_for(event,policy),keep,veto)
    if r is None:
        return dict(value=value,slot=None,id=None,mark=None,verified=False)
    return dict(value=value,slot=m,id=r["id"],mark=marks[r["id"]],
                verified=bool(within(r["point"],labels[h][m])))


def decisions(g):
    a,b,c,d=[g[s]["value"] for s in ORDER]
    return ["defer" if x is None else ("hit" if x==i else "wrong")
            for i,x in enumerate((match(a,c,d),match(b,c,d)))]


def assess(events,results):
    groups=defaultdict(dict)
    for h,e in events.items():
        require(e["s"] not in groups[e["k"]])
        groups[e["k"]][e["s"]]=results[h]
    clips=Counter()
    evidence=Counter()
    supplied=Counter()
    changed={}
    for k,g in groups.items():
        stages = ORDER if len(g)==4 else ORDER[2:]
        require(set(g)==set(stages))
        pos=position([g[s]["value"] for s in stages],stages)
        prefix="maintenance" if len(g)==4 else "assembly"
        clips[prefix]+=1
        clips[prefix+"_correct"]+=pos["correct"]
        clips[prefix+"_all_sites"]+=pos["all_ok"]
        for r in g.values():
            if r["id"]:
                supplied[r["mark"]]+=1
                clips["point_hit"]+=int(r["verified"])
                clips["fills"]+=1
        if len(g)!=4:
            continue
        for a in ("hit","wrong","abstain","joint"):
            clips[a]+=pos[a]
        changed[k]=decisions(g)
        for i,answer in enumerate(changed[k]):
            if answer=="defer":
                continue
            used=[g[s] for s in (ORDER[i],"15","18") if g[s]["id"]]
            if not used:
                continue
            quality="external" if any(r["mark"] not in ("rig","unknown") for r in used) else (
                "unknown" if any(r["mark"]=="unknown" for r in used) else "rig")
            evidence[answer+"_"+quality]+=1
            if all(r["verified"] for r in used):
                evidence[answer+"_point"]+=1
    return dict(clips,filled_by=dict(supplied),dependent=dict(evidence)),changed

def transition(ref,current):
    require(set(ref)==set(current))
    return dict(Counter(a+"_"+b for k,r in ref.items() for a,b in zip(r,current[k])))


def task(events,marks,labels,scores,policy="cv",veto=False):
    ids=set(ids_for(events))
    picks=dict(base=set(),unfiltered=ids,known={i for i in ids if marks[i]=="rig"},
               possible={i for i in ids if marks[i] in ("rig","unknown")})
    names=list(next(iter(scores.values())))
    for n in names:
        picks[n]={i for i in ids if scores[i][n]>0}
    original=[fuse(e,path_for(e,policy),ids)[2] for e in events.values()]
    fills={r["id"] for r in original if r}
    # Fixed offline quota only for pre-existing outputs. No alternative may enter.
    if veto:
        for name in PRIMARY:
            if name in names:
                margins={i:scores[i][name] for i in fills}
                picks[name+"_quota"]=top(margins,len(fills)-round(len(fills)/4))
                if "kind" in picks:
                    # Additional retrospective comparison at the semantic filter's retained count.
                    picks[name+"_matched"]=top(margins,len(fills & picks["kind"]))
    # Check whether a correct pin is ever in the selectable pool, for scoring only.
    picks["confirmed"]={r["id"] for h,e in events.items() for m in path_for(e,policy)
                       for r in e["slots"][m] if within(r["point"],labels[h][m])}
    trail={}
    output={}
    q={}
    for n,keep in picks.items():
        rows={h:audit_row(h,r,policy,keep,marks,labels,veto) for h,r in events.items()}
        trail[n]=rows
        stat,details=assess(events,rows)
        q[n]=details
        output[n]=stat
    for n,stat in output.items():
        stat["vs_unfiltered"]=transition(q["unfiltered"],q[n])
        stat["vs_cv"]=transition(q["cv"],q[n])
        stat["vs_base"]=transition(q["base"],q[n])
    return output,trail,q


def run(root,prior):
    events,jobs,marks,labels,meta,scores=verify(root,prior)
    detail=dict(scores=scores)
    summary=dict(protocol=meta)
    methods=list(next(iter(scores.values())))
    for tag,drop in GROUPS.items():
        ev=subset(events,drop)
        owners=ids_for(ev)
        require(ev and owners)
        pools={}
        missing={h:e for h,e in ev.items() if e["base"] in (None,0)}
        for policy in ("all","cv","missing"):
            scope=missing if policy=="missing" else ev
            route="all" if policy=="all" else "cv"
            active=ids_for(scope,route)
            pools[policy]=point_table(active,jobs,marks,scores)
            pools[policy]["events"]=len(scope)
            pools[policy]["with_candidate"]=sum(bool(ids_for({h:e},route)) for h,e in scope.items())
        comp={a+"_vs_"+b:compare(owners,marks,scores,a,b)
              for a,b in (("cv","glm"),("cv","kind"),("resnet","kind"),("shape","kind"),
                          ("pink","kind"),("shape","glm"),("blind","glm"),("kind_blind","kind"))
              if a in methods and b in methods}
        table=dict(events=len(ev), operators=len({z["person"] for z in ev.values()}),
                   clips=len({z["k"] for z in ev.values()}),pool=pools,paired=comp)
        for name,veto in (("fill",False),("veto",True)):
            rows,trace,q=task(ev,marks,labels,scores,"cv",veto)
            if tag=="all":
                detail[name]=dict(rows=trace,queries=q)
            table[name]=rows if tag=="all" else {n:r for n,r in rows.items() if n in
                ("base","unfiltered","known","possible","confirmed",*PRIMARY) or n.endswith(("_quota","_matched"))}
        summary[tag]=table
    summary["paths"]={}
    for policy in FIXED:
        table,_,_=task(events,marks,labels,scores,policy)
        summary["paths"][policy]={n:{k:r.get(k,0) for k in
            ("hit","wrong","abstain","joint","assembly_all_sites","fills","filled_by","dependent")}
            for n,r in table.items() if n in ("base","unfiltered","known","possible","confirmed",*PRIMARY)}
    save(root/"detail.json",detail)
    save(root/"summary.json",summary)
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("prior",type=Path)
    a=cli.parse_args()
    result=run(**vars(a))
    for tag in ("rest","all"):
        v=result[tag]
        print(tag,v["events"],v["pool"]["all"]["labels"])
        for n,r in v["fill"].items():
            p=v["pool"]["all"]["methods"].get(n,{})
            print(n,p.get("correct"),p.get("balanced"),*(r[k] for k in ("hit","wrong","abstain","joint")),
                  r.get("filled_by",{}))
