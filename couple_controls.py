"""Post-hoc matched-pool CV controls and alternative GLM display. No fitting or threshold search."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
from PIL import Image

from contact_track import read, require, save
from couple_cv import location, windows
from couple_inputs import hands_by_frame
from couple_score import (decode, delta, correct, usable, role_summary, rank_cues, position,
                          totals, ORDER, SPLITS, within)
from evidence_glm import sha
from pivot_score import match


def controls(root,labels):
    import cv2
    cv2.setNumThreads(1)
    meta={f:sha((root/f).read_bytes()) for f in ["frames.zip","key.json","plan.json","candidates.json"]}
    records=read(root/"candidates.json")["rows"]
    key=read(root/"key.json")
    plan=read(root/"plan.json")["pool"]
    out={}
    with ZipFile(root/"frames.zip") as z:
        for h,r in key.items():
            frames=[np.asarray(Image.open(BytesIO(z.read(i+".png")))) for i in r["frames"]]
            t=plan[r["k"]]["events"][r["s"]]["views"][1]
            hand=hands_by_frame(labels/r["k"]/"hands.csv",{t})[t]
            hand[(hand<0).any(-1)|(hand>=[560,315]).any(-1)]=np.nan
            motion=windows(frames)
            out[h]={}
            for kind in ("rgb","hands"):
                pts=[entry["p"] for entry in records[h][kind]["candidates"]]
                require(len(pts)==2)
                out[h][kind]=rank_cues(frames,pts,hand,motion)
    save(root/"control_picks.json",dict(meta=meta,rows=out))


def tile_results(root):
    res=read(root/"tiles.json")
    ids=set()
    out=defaultdict(dict)
    require(set(res["frozen"]) == {"auto.zip","review.zip","couple_tiles.py","couple_glm.py","evidence_glm.py"})
    for f, expected in res["frozen"].items():
        path=Path(__file__).with_name(f) if f.endswith(".py") else root/f
        require(sha(path.read_bytes())==expected)
    for name in ("auto","review"):
        spec=read(root/(name+"_map.json"))
        require(spec["digest"]==res["frozen"][name+".zip"])
        for h,row in spec["rows"].items():
            for name1,t in row.items():
                if name1=="ends":
                    continue
                ids.add(t["id"])
                require(set(res["rows"][t["id"]]) == {"movie", "still"})
                out[h][name1]={k:decode(y,t["flip"]) for k,y in res["rows"][t["id"]].items()}
    require(set(res["rows"])==ids)
    top=[i for r in res["rows"].values() for v in r.values() for i in v["top"]]
    require(len(top)==4*len(ids))
    return out,dict(forwards=len(top),top_ab=sum(t in res["model"]["labels"] for t in top),
                    peak=res["peak_mib"],seconds=round(sum(z["seconds"] for z in res["logs"]),2),
                    visual=sorted(set(z["visual"] for z in res["logs"])))


def consistent_pick(readout, fallback):
    x=readout["first"]
    return x if x is not None and x==readout["swapped"] else fallback


def replay(rows, tag, split):
    decisions=defaultdict(list)
    for h,r in rows.items():
        picks={"pair":0, **r["control"][tag]}
        for mode in ["movie","still"]:
            picks["glm_"+mode]=r["choices"][tag][mode]["pick"]
            picks["tile_"+mode]=r["tile"][tag][mode]["pick"]
        for name,reader in (("ring",r["choices"]),("tiles",r["tile"])):
            for base in ("pair","contact"):
                picks[name+"_else_"+base]=consistent_pick(reader[tag]["movie"],picks[base])
        for method,index in picks.items():
            chosen=r["cv"][tag]["candidates"][index or 0]
            decisions[method].append((r,chosen))
    results={}
    for name, data in decisions.items():
        by_clip=defaultdict(dict)
        for r,item in data:
            by_clip[r["k"]][r["s"]]=location(item,"both",r["cv"]["axis"])
        stages=ORDER if split=="maintenance" else ("15","18")
        loc=totals([position([x[s] for s in stages],stages) for x in by_clip.values()])
        results[name]=dict(auto=loc)
    for metric,strict,label in (("p",True,"nut"),("pq",True,"clear_pair"),("pq",False,"inclusive")):
        flag={name:[correct(pair,r["mark"],metric) for r,pair in data if usable(r["mark"],metric,strict)]
              for name,data in decisions.items()}
        for name, values in flag.items():
            results[name][label]=dict(n=len(values),hit=sum(values),glm_vs=delta(values,flag["glm_movie"]),
                                      tile_vs=delta(values,flag["tile_movie"]))
    return results


def joint_points(rows, tag="rgb"):
    """Contrast separate maxima and directed pairs on exactly the same readable endpoints."""
    result = {}
    for strict in (True, False):
        cases = [r for r in rows.values() if usable(r["mark"],"pq",strict)]
        out = {}
        for radius in (10, 15, 20):
            flags = {k:[] for k in ("separate","direct","pair","movie","tiles")}
            for r in cases:
                c = r["cv"][tag]
                pair = c["candidates"]
                options = [c,c["visible"],pair[0],pair[r["choices"][tag]["movie"]["pick"] or 0],
                           pair[r["tile"][tag]["movie"]["pick"] or 0]]
                for k,item in zip(flags,options):
                    flags[k].append(correct(item,r["mark"],"pq",radius))
            out[str(radius)] = dict(hits={k:sum(v) for k,v in flags.items()},
                                    pair_vs={k:delta(v,flags["pair"]) for k,v in flags.items() if k!="pair"})
        result["clear" if strict else "inclusive"] = dict(n=len(cases),radii=out)
    return result


def same_color(rows, touching=False):
    """Only call a proposal set matched when the two distinct pink sites map uniquely."""
    cases=[r for r in rows.values() if "nut" in r["review"] and (not touching or r["mark"]["touch"])]
    aligned=[]
    for r in cases:
        pts=[c["p"] for c in r["cv"]["rgb"]["candidates"]]
        m=r["mark"]
        assignments=[i for i in (0,1) if within(pts[i],m["p"]) and within(pts[1-i],m["other"])]
        if len(assignments)==1:
            aligned.append((r,assignments[0]))
    hits=defaultdict(int)
    for r,i in aligned:
        methods=dict(pair=0,contact=r["control"]["rgb"]["contact"],motion_contact=r["control"]["rgb"]["rgb"],
                     movie=r["choices"]["rgb"]["movie"]["pick"],tiles=r["tile"]["rgb"]["movie"]["pick"])
        for name,j in methods.items():
            hits[name]+=int((j or 0)==i)
    return dict(n=len(cases),less_pink=sum(r["cues"]["other"]["color"]==1 for r in cases),
                aligned=len(aligned),people_aligned=len({r["person"] for r,_ in aligned}),hits_aligned=dict(hits))


def paired_queries(rows):
    """One outcome per removal. Keep abstention separate from a wrong recommendation."""
    clips=defaultdict(dict)
    for r in rows.values():
        clips[r["k"]][r["s"]]=r["values"]["auto"]
    states=("hit","wrong","abstain")
    def outcomes(clip,name):
        u,v,a,b=[clip[s][name] for s in ORDER]
        for i,x in enumerate((u,v)):
            pick=match(x,a,b)
            yield "abstain" if pick is None else ("hit" if pick==i else "wrong")
    out={}
    for left,right in (("q","pair"),("direct","pair"),("pair","movie"),
                       ("head_read","pair"),("nut_read","pair")):
        table={k:dict.fromkeys(states,0) for k in states}
        for clip in clips.values():
            require(set(clip)==set(ORDER))
            for a,b in zip(outcomes(clip,"rgb_"+left),outcomes(clip,"rgb_"+right)):
                table[a][b]+=1
        out[left+"_to_"+right]=table
    return out


def interventions(rows):
    """Post-hoc diagnostic on fixed clips, never a selectable method. Keep missing references fixed."""
    clips=defaultdict(dict)
    for r in rows.values():
        clips[r["k"]][r["s"]]=r
    for group in clips.values():
        require(set(group)==set(ORDER) and len({r["same_order"] for r in group.values()})==1)
    output={}
    for same in (False,True):
        for shared in (False,True):
            selected=[v for v in clips.values() if v[ORDER[0]]["same_order"]==same and
                      (not shared or all(r["cv"]["axis"] for r in v.values()))]
            if not selected:
                continue
            label=("same" if same else "reverse")+("_full" if shared else "_all")
            results=output[label]={"clips":len(selected)}
            for mode in ("baseline","clear_p","clear_q","p","q","pq","axis"):
                scores=[]
                used=estimated=0
                for group in selected:
                    seq=[]
                    for s in ORDER:
                        r=group[s]
                        m=r["mark"]
                        ref=r["cv"]["axis"]
                        pair=r["method"]["rgb_pair"]
                        if mode=="axis" and m["axis"]:
                            ref=m["axis"]
                            used+=1
                        elif mode not in ("baseline","axis") and pair:
                            pair=dict(pair)
                            for k in mode.split("_")[-1]:
                                if m[k] and m[k+"_grade"] >= (2 if mode.startswith("clear_") else 1):
                                    pair[k]=m[k]
                                    used+=1
                                    estimated+=int(m[k+"_grade"]==1)
                        seq.append(location(pair,"both",ref))
                    scores.append(position(seq,ORDER))
                results[mode]=dict(used=used,estimated=estimated,**totals(scores))
    return output


def aligned_ends(rows):
    matched=[r for r in rows.values() if usable(r["mark"],"pq",True)
             and correct(r["method"]["rgb_pair"],r["mark"],"pq")]
    return dict(n=len(matched),**{mode:sum(r["choices"]["ends"][mode]["pick"]==0 for r in matched)
                                 for mode in ("movie","still")})


def summary(rows):
    out={}
    for name in ("ends","other","near","touching"):
        task="role" if name=="ends" else "nut"
        condition={"near":"near","touching":"touch"}.get(name)
        subset=[r for r in rows.values() if task in r["review"] and
                (condition is None or r["mark"][condition])]
        shifted=[dict(r,review=r["tile"]) for r in subset]
        counts=role_summary(shifted,task)
        for key,x in [("ring",subset),("tiles",shifted)]:
            counts[key+"_time_changed"]=sum(r["review"][task]["movie"]["pick"]!=r["review"][task]["still"]["pick"]
                                            for r in x)
            if task=="nut":
                counts[key+"_same_as_color"]=sum(r["review"]["nut"]["movie"]["pick"]==
                                                  r["review"]["color"]["movie"]["pick"] is not None for r in x)
        out[name]=counts
    return out


def run(root):
    rows=read(root/"detail.json")
    controls=read(root/"control_picks.json")
    for f,h in controls["meta"].items():
        require(h==sha((root/f).read_bytes()))
    tiles,model=tile_results(root)
    require(set(tiles)==set(rows)==set(controls["rows"]))
    for h,r in rows.items():
        r.update(control=controls["rows"][h],tile=tiles[h])
    save(root/"analysis.json",rows)
    public=dict(model=model,roles=summary(rows),other=same_color(rows),touch=same_color(rows,True),
                aligned_ends=aligned_ends(rows))
    for split in SPLITS:
        group={h:r for h,r in rows.items() if r["split"]==split}
        shared=[r for r in group.values() if r["cv"]["axis"] and r["mark"]["axis"]]
        both=sum(all(within(r["cv"]["axis"][x],r["mark"]["axis"][x],10) for x in ("a","b")) for r in shared)
        public[split]=dict(axis=dict(both=len(shared),within=int(both)),roles=summary(group),
                           other=same_color(group),touch=same_color(group,True),
                           joint_points={tag:joint_points(group,tag) for tag in ("rgb","hands")},
                           rgb=replay(group,"rgb",split),hands=replay(group,"hands",split))
        if split=="maintenance":
            public[split]["transitions"]=paired_queries(group)
            public[split]["interventions"]=interventions(group)
            for name,stages in (("loosen",ORDER[:2]),("tighten",ORDER[2:])):
                part=[r for r in group.values() if r["s"] in stages and usable(r["mark"],"p",True)]
                cv=[correct(r["method"]["rgb_pair"],r["mark"],"p") for r in part]
                glm=[correct(r["method"]["rgb_movie"],r["mark"],"p") for r in part]
                public[split][name]=dict(n=len(part),cv=sum(cv),glm=sum(glm),glm_vs_cv=delta(cv,glm))
    save(root/"controls.json",public)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--labels",type=Path)
    args=parser.parse_args()
    if args.labels:
        controls(args.root,args.labels)
    else:
        run(args.root)
