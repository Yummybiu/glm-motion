"""Grade identity and action separately. Reference tracks are restricted to selection and scoring."""
import argparse
import importlib.util
from collections import Counter
from pathlib import Path
from motion_decide import budget,decisions,direction,with_prefix
from motion_pool import check,digest,load,write
from motion_review import MODES,ident,parse,unpack
from motion_select import get_gold
from motion_long import get_long_gold
from vision import iou,measure


def audit_track(doc,filename,track,box):
    if box is None:
        return dict(ok=False,iou=0.,best=False,margin=0.)
    uid,=[m["id"] for m in doc["images"] if m["file_name"]==filename]
    distances={}
    for a in doc["annotations"]:
        if a["image_id"]==uid:
            x,y,w,h=a["bbox"]
            distances[a["track_id"]]=iou(box,[x,y,x+w,y+h])
    s=distances.pop(track)
    margin=s-max([0.,*distances.values()])
    return dict(ok=s>=.5 and margin>0,iou=round(s,6),best=margin>0,margin=round(margin,6))


def verify(folder):
    def source(name):
        return digest(Path(importlib.util.find_spec(name).origin))
    inp=load(folder/"requests.json")
    meta=load(folder/"pool_meta.json")
    check(meta["source"]==digest(folder/"requests.json"))
    check(meta["code"]==source("motion_pool") and meta["flow"]==source("flow") and
          meta["vision"]==source("vision"))
    pairs=load(folder/"pairs.json")
    check(pairs["meta"]["requests"]==meta["source"])
    check(pairs["meta"]["pool"]==digest(folder/"pool_meta.json") and
          pairs["meta"]["code"]==source("motion_pair") and
          pairs["meta"]["extractor"]==source("relay_cv"))
    check(set(pairs["meta"]["rows"])=={q["id"] for q in inp["requests"]})
    pose=load(folder/"pose_meta.json")
    check(pose["code"]==source("motion_repose") and pose["input"]==digest(folder/"pairs.json"))
    check(pose["weights"] in meta["engine"]["weights"].values())
    colors=load(folder/"appearance.json")
    check(colors["code"]==source("motion_appearance") and colors["pair"]==pose["input"])
    check(set(colors["rows"])==set(pairs["rows"]))
    archive=folder/"review.zip"
    jobs,_=unpack(archive)
    glm=load(folder/"review.json")
    check(pairs["meta"]["archive"]==digest(archive))
    check(all(glm["meta"][n]==v for n,v in ident(archive).items()))
    check({r["job"] for r in pairs["rows"].values()}==set(jobs)==set(glm["rows"]))
    check(len(pairs["rows"])==len(jobs))
    for row in pairs["rows"].values():
        anchor,*ends=row["ids"]
        check(row["order"] in ([0,1],[1,0]))
        check(jobs[row["job"]]==[anchor]+[ends[n] for n in row["order"]])
    check(all(set(v)==set(MODES) for v in glm["rows"].values()))
    logs=glm["logs"]
    check(all(r["visual"]==288 and r["seconds"]>0 for r in logs))
    runs={}
    for mode in MODES:
        size=1 if mode=="free" else 2
        results=[x for row in glm["rows"].values() for x in row[mode]]
        reads=sum(x["n"] for x in logs if x["mode"]==mode)
        check(reads==len(results)==size*len(jobs))
        check(all(len(row[mode])==size for row in glm["rows"].values()))
        runs[mode]=dict(reads=reads,seconds=round(sum(x["seconds"] for x in logs if x["mode"]==mode),2))
        if mode=="free":
            check(all(parse(r["raw"])==r["choice"] for r in results))
            runs[mode].update(valid=sum(r["choice"] is not None for r in results),
                              a=sum(r["choice"]==0 for r in results),limit=sum(r["tokens"]==40 for r in results),
                              with_prefix=sum(with_prefix(r["raw"]) is not None for r in results),
                              prefixed_a=sum(with_prefix(r["raw"])==0 for r in results))
        else:
            runs[mode].update(top_ab=sum(r["top"] in glm["model"]["labels"] for r in results),
                              a=sum(r["gap"]>0 for r in results),ties=sum(r["gap"]==0 for r in results))
    meta=dict(peak_mib=glm["peak_mib"],visual=288,batch=glm["meta"]["batch"],runs=runs,
              model={k:glm["model"][k] for k in ("model","gpu","attention","torch","transformers")})
    return inp["requests"],pairs,colors["rows"],glm["rows"],meta


def audit(root,folder):
    requests,pairs,controls,glm,meta=verify(folder)
    gold=load(folder/"truth.json")
    if (folder/"selection.json").exists():
        sel=load(folder/"selection.json")
        check(sel["truth"]==digest(folder/"truth.json") and sel["requests"]==digest(folder/"requests.json"))
        check(sel["code"]==digest(Path(__file__).with_name("motion_long.py" if sel.get("stress") else "motion_select.py")))
    check(set(gold)=={q["id"] for q in requests} and len(gold)==len(requests))
    rows={}
    for q in requests:
        k=q["id"]
        path=folder/"pool"/(k+".json")
        check(digest(path)==pairs["meta"]["rows"][k])
        r=load(path)
        check(k==r["id"] and q["side"]==r["side"])
        g=(get_long_gold if q.get("stress") else get_gold)(root,q,gold[k])
        check(len(r["tracks"])==4 and r["estimate"]==measure(r["tracks"],q["side"]))
        doc=load(root/"posetrack_data"/Path(q["files"][0]).parts[1]/(g["seq"]+".json"))
        start,end=r["tracks"][0],r["tracks"][-1]
        def last(box):
            return audit_track(doc,q["files"][-1],g["track"],box)
        base=direction(r["estimate"])
        first=audit_track(doc,q["files"][0],g["track"],start["box"])
        old=last(end["box"])
        alt=[last(b) for b in r["alts"]]
        can=bool(r["estimate"] and alt)
        check(can==(k in pairs["rows"]))
        d=dict(id=k,original=base,truth=g["label"],start=first,old=old,eligible=can,
               risk=r["risk"],any_tail=old["ok"] or any(a["ok"] for a in alt),
               challenger=old,alternate=base,change={},info={})
        if can:
            pair=pairs["rows"][k]
            a=load(folder/"poses"/(k+".json"))
            check(a["id"]==k and a["box"]==r["alts"][pair["competitor"]])
            check(a["estimate"]==measure([start,a],q["side"]))
            pred=glm[pair["job"]]
            decisions0,signals=decisions(pair,a["flow"],pred)
            decisions0.update({name:x>0 for name,x in controls[k].items()})
            d.update(alternate=direction(a["estimate"]),challenger=alt[pair["competitor"]],
                     change=decisions0,info=signals,flow=a["flow"],order=pair["order"],
                     free=pred["free"][0]["choice"])
        rows[k]=d
    return rows,meta


def stats(rows,name,chosen):
    c=Counter()
    for k,r in rows.items():
        switch=k in chosen and r["change"].get(name,False)
        before=r["original"]==r["truth"]
        after=(r["alternate"]==r["truth"]) if switch else before
        original=r["old"]["ok"]
        target=r["challenger"]["ok"] if switch else original
        anchor=r["start"]["ok"]
        was_ok=before and anchor and original
        now_ok=after and anchor and target
        c.update(dict(correct=int(after),changed=int(switch),
              gain=int(after and not before),loss=int(before and not after),
              wrong=int(not after and r["original"]!="--"),missing=int(r["original"]=="--"),
              grounded=int(now_ok),ground_gain=int(now_ok and not was_ok),ground_loss=int(was_ok and not now_ok),
              gain_verified=int(after and not before and now_ok),tail=int(target),
              tail_gain=int(target and not original),tail_loss=int(original and not target)))
    return dict(c,net=c["gain"]-c["loss"])


def summary(rows):
    methods=sorted(next(r["change"] for r in rows.values() if r["eligible"]))
    eligible=[x for x in rows.values() if x["eligible"]]
    b=Counter()
    for r in rows.values():
        fail=r["truth"]!=r["original"]
        can=r["eligible"]
        rescued=fail and can and r["alternate"]==r["truth"]
        good0=r["start"]["ok"]
        good1=r["challenger"]["ok"]
        b.update(dict(total=1,reviewable=int(can),missing=int(r["original"]=="--"),initial_fail=int(fail),
                    same_answer=int(can and r["original"]==r["alternate"]),
                    possible=int(rescued),possible_verified=int(rescued and good0 and good1),
                    start_ok=int(good0),any_tail_ok=int(r["any_tail"]),
                    can_recover_tail=int(can and not r["old"]["ok"] and good1),
                    oracle_paired=int(good0 and ((not fail and r["old"]["ok"]) or (can and good1 and r["alternate"]==r["truth"])))))
    analysis={}
    for mode in ("real","gray","donor"):
        a=[r["info"][mode] for r in eligible]
        analysis[mode]=dict(strict_agreement=sum(x["first"]*x["second"]>0 for x in a),
              tie=sum(x["margin"]==0 for x in a),
              changed_from_real=sum((r["info"]["real"]["margin"]>0)!=(r["info"][mode]["margin"]>0) for r in eligible))
    policies={"all":set(rows),"flow20":budget(rows),"flow10":budget(rows,.1),
              "flow30":budget(rows,.3),"confidence20":budget(rows,.2,"confidence")}
    results={}
    for name,keys in policies.items():
        picks=[rows[k] for k in keys if rows[k]["eligible"]]
        results[name]=dict(slots=len(keys),reviewable=len(picks),
             errors_available=sum(x["original"]!=x["truth"] for x in picks),
             can_fix=sum(x["original"]!=x["truth"]==x["alternate"] for x in picks),
             methods={k:stats(rows,k,keys) for k in methods})
    # On disagreement, abstain, including any missing initial result. Never relabel an error as a fix.
    abstain={}
    for name in ("resnet","glm","agree"):
        offered=[r for r in rows.values() if r["original"]!="--" and
                 not (r["change"].get("interrupted_swap",False) and
                      r["change"][name]!=r["change"]["color"])]
        abstain[name]=dict(answered=len(offered),correct=sum(r["original"]==r["truth"] for r in offered))
    distribution=dict(Counter(r["truth"] for r in rows.values()))
    conflict=[r for r in rows.values() if r["truth"][0]!=r["truth"][1]]
    b.update(interrupted=sum(r["change"]["interrupted_swap"] for r in eligible),
             opposite=len(conflict),opposite_hit=sum(r["original"]==r["truth"] for r in conflict))
    return dict(counts=dict(b),target=distribution,orders=analysis,policies=results,abstain_disagreement=abstain)


def run(root,folder,legacy=False):
    rows,meta=audit(root,folder)
    groups={"all":rows}
    if legacy:
        for prefix in ("p","h","e"):
            groups[prefix]={i:r for i,r in rows.items() if i.startswith(prefix)}
        groups["without_example"]={i:r for i,r in rows.items() if i!="p027"}
    result=dict(protocol=meta,results={name:summary(sub) for name,sub in groups.items()})
    write(folder/"outcomes.json",rows)
    write(folder/"report.json",result)
    print(result["results"]["all"]["counts"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--legacy",action="store_true")
    run(**vars(p.parse_args()))
