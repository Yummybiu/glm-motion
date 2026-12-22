"""Replay a label-free check of a motion tool, opening the saved review only on demand."""
import argparse
import json
from pathlib import Path

from motion_decide import decisions,direction,interrupted
from motion_pool import check,digest,load
from vision import measure


def gate(estimate,flow,review):
    if estimate is None:
        return "unavailable",None
    if not interrupted(flow):
        return "keep",estimate
    change,recompute=review()
    if not change:
        return "checked_keep",estimate
    result=recompute()
    check(result is not None)
    return "replace",result


def replay(folder,mode,key=None):
    """Read-only offline replay. Costs of collecting all proposals are paid in the audit."""
    pool={q["id"]:q for q in load(folder/"requests.json")["requests"]}
    check(mode in ("glm","agree","color","resnet","both","verified"))
    check(key is None or key in pool)
    pairs=load(folder/"pairs.json")
    check(digest(folder/"requests.json")==pairs["meta"]["requests"])
    check(load(folder/"pose_meta.json")["input"]==digest(folder/"pairs.json"))
    reader={}
    def receipt(h):
        if not reader:
            check(digest(folder/"review.zip")==pairs["meta"]["archive"])
            obj=load(folder/"review.json")
            check(obj["meta"]["archive"]==pairs["meta"]["archive"])
            reader.update(obj["rows"])
        return reader[h]
    for k in ([key] if key else sorted(pool)):
        path=folder/"pool"/(k+".json")
        check(digest(path)==pairs["meta"]["rows"][k])
        x=load(path)
        check(x["id"]==k and x["side"]==pool[k]["side"])
        est=measure(x["tracks"],x["side"])
        check(est==x["estimate"])
        record=dict(id=k,original=direction(est),method=mode,reviewed=False,
                    queried_glm=False,recomputed=False)
        if k not in pairs["rows"]:
            check(not x["alts"] or not est)
            status,result=("unavailable" if not est else "no_alternative"),est
        else:
            y=load(folder/"poses"/(k+".json"))
            check(k==y["id"])
            flow=y["flow"]
            def review():
                record["reviewed"]=True
                pair=pairs["rows"][k]
                j=1+pair["competitor"]
                cv={a:pair[a][j]>pair[a][0] for a in ("resnet","color")}
                both=all(cv.values())
                if mode in cv:
                    change=cv[mode]
                elif mode=="both" or (mode=="verified" and not both):
                    change=both
                else:
                    flags,logits=decisions(pair,flow,receipt(pair["job"]))
                    record["queried_glm"]=True
                    record["gaps"]=logits["real"]
                    change=flags["interrupted_"+mode]
                def recompute():
                    record["recomputed"]=True
                    check(y["box"]==x["alts"][j-1])
                    return measure([x["tracks"][0],y],x["side"])
                return change,recompute
            status,result=gate(est,flow,review)
        yield dict(**record,status=status,answer=direction(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--mode",choices=("glm","agree","color","resnet","both","verified"),default="glm")
    p.add_argument("--key")
    for result in replay(**vars(p.parse_args())):
        print(json.dumps(result,allow_nan=False))
