"""Operational selectors. No target boxes or true answers are available to these functions."""
import math
from motion_pool import check
from motion_review import parse


def with_prefix(raw):
    """Permit plain prefatory text only, never infer a choice from prose."""
    pos=raw.find("<")
    if pos<0 or not raw[pos:].startswith("<tool_call>"):
        return None
    return parse(raw[pos:])


def interrupted(flow):
    """Terminal continuity check, independent of the two candidates' appearance."""
    return flow["n"]<10 or flow["support"][0]<.5


def align(order, a, b):
    """Positive always favors replacing the current detection."""
    check(order in ([0,1],[1,0]))
    check(math.isfinite(a) and math.isfinite(b))
    sign=1 if order==[1,0] else -1
    x,y=sign*a,-sign*b
    return dict(margin=(x+y)/2,first=x,second=y)


def decisions(pair,flow,row):
    idx=pair["competitor"]+1
    vision=pair["resnet"][idx]-pair["resnet"][0]
    color=pair["color"][idx]-pair["color"][0]
    optical=flow["support"][1]-flow["support"][0]
    strong_motion=flow["n"]>=10 and abs(optical)>.15
    combo=optical>0 if strong_motion else vision>.05 and color>0
    out=dict(keep=False,swap=True,resnet=vision>0,color=color>0,
             flow=optical>0,combo=combo)
    info={}
    for name in ("real","gray","donor"):
        a,b=[x["gap"] for x in row[name]]
        info[name]=align(pair["order"],a,b)
        out["glm" if name=="real" else name]=info[name]["margin"]>0
    r=info["real"]
    out["single"]=r["first"]>0
    out["agree"]=min(r["first"],r["second"])>0
    out["glm_resnet"]=out["glm"] and out["resnet"]
    out["glm_combo"]=out["glm"] and combo
    free=row["free"][0]["choice"]
    out["free"]=free is not None and pair["order"][free]==1
    relaxed=with_prefix(row["free"][0]["raw"])
    out["preface"]=relaxed is not None and pair["order"][relaxed]==1
    # Exploratory arm after inspection of a development failure with zero flow returns.
    trigger=interrupted(flow)
    out["interrupted_swap"]=trigger
    for a in ("resnet","color","glm","agree","free"):
        out["interrupted_"+a]=trigger and out[a]
    out["interrupted_both"]=trigger and out["resnet"] and out["color"]
    out["interrupted_verified"]=out["interrupted_both"] and out["agree"]
    return out,info


def budget(rows,share=.2,field="flow"):
    check(0<=share<=1)
    has=[k for k,r in rows.items() if r["risk"]["status"]=="answered"]
    return set(sorted(has,key=lambda k:(-rows[k]["risk"][field],k))[:math.ceil(share*len(has))])


def direction(est):
    if not est:
        return "--"
    return "".join("U" if v<0 else "D" if v>0 else "-" for v in (est["screen"],est["body"]))
