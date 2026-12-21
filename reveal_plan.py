"""Freeze action windows and anonymous anchors. No result, action ID or sensor in visual requests."""
import argparse
import json
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZipInfo

from PIL import Image

from contact_track import require, read, save
from evidence_glm import sha
from couple_plan import sha_digest

FIRST=("before","after")
SLOTS=FIRST+("before4","after4")
MODES=("first","before","after","dummy_before","dummy_after")


def times(e):
    a,b=e["x"]-8,e["y"]+4
    require(a>=11 and e["x"]<=e["views"][0]<e["views"][1]<e["views"][2]<=e["y"])
    return dict(zip(SLOTS,(a,b,a+4,b+4)))


def routes(first):
    require(first in FIRST)
    return first+"4", FIRST[1-FIRST.index(first)]


def plan(old,root):
    prior=read(old/"plan.json")
    key=read(old/"key.json")
    inputs=read(old/"candidates.json")
    for name,file in (("plan","plan.json"),("key","key.json"),("inputs","frames.zip")):
        require(sha((old/file).read_bytes())==inputs["meta"][name])
    require(set(key)==set(inputs["rows"]))
    jobs={}
    index={}
    for h,r in key.items():
        k,s=r["k"],r["s"]
        require(h==r["frames"][1])
        e=prior["pool"][k]["events"][s]
        t=times(e)
        oldset=set(e["views"])
        used=index.setdefault(k,set())
        require(len(oldset.union(t.values()))==7 and not used.intersection(oldset.union(t.values())))
        used.update(oldset.union(t.values()))
        cv=inputs["rows"][h]
        pair=cv["rgb"]["candidates"][0]
        jobs[h]=dict(**r,when=t,base=e["views"],axis=cv["axis"],pair=pair)
    v=dict(pool={k:dict(events={s:dict(views=list(times(e).values())[:2]) for s,e in z["events"].items()})
                 for k,z in prior["pool"].items()},
           jobs=jobs,origin=sha((old/"plan.json").read_bytes()),auto=sha((old/"candidates.json").read_bytes()))
    dest=root/"plan.json"
    if dest.exists():
        require(read(dest)==v)
    else:
        save(dest,v)
    return v


def raw(labels,k,t):
    b=(labels/k/"rgb"/f"{t:06d}.jpg").read_bytes()
    with Image.open(BytesIO(b)) as im:
        require(im.size==(1280,720))
        im=im.convert("RGB").resize((560,315),Image.Resampling.LANCZOS)
    return sha(b),im


def prepare(labels,root):
    jobs=read(root/"plan.json")["jobs"]
    hashes={}
    for h,z in jobs.items():
        hashes[h]={}
        for m,t in z["when"].items():
            digest,im=raw(labels,z["k"],t)
            hashes[h][m]=digest
    dest=root/"hashes.json"
    if dest.exists():
        require(read(dest)==hashes)
    else:
        save(dest,hashes)
    return hashes


def archive(labels,root,initial=False):
    jobs=read(root/"plan.json")["jobs"]
    source={} if initial else prepare(labels,root)
    tag="start" if initial else "follow"
    rows={}
    written=set()
    with ZipFile(root/(tag+".zip"),"w") as out:
        for h,r in sorted(jobs.items()):
            ims={}
            slots=list(zip(("t0","t1","t2"),r["base"],r["frames"]))
            if not initial:
                slots.extend((m,r["when"][m],source[h][m]) for m in FIRST)
            for key,t,check in slots:
                digest,im=raw(labels,r["k"],t)
                require(digest==check)
                buf=BytesIO()
                im.save(buf,"PNG")
                data=buf.getvalue()
                tok=sha(data)
                if tok not in written:
                    out.writestr(ZipInfo(tok+".png"),data)
                    written.add(tok)
                ims[key]=tok
            # A follow-up sees only the requested image in addition to the source triplet.
            for m in (MODES[:1] if initial else MODES[1:]):
                images=[ims["t"+str(j)] for j in range(3)]
                if m!="first":
                    images.append(ims["t1" if m.startswith("dummy") else m])
                side=m.split("_")[-1]
                rec=dict(frames=images,p=r["pair"]["p"],q=r["pair"]["q"],side=side)
                i=sha_digest([h,m])
                require(i not in rows)
                rows[i]=rec
        out.writestr(ZipInfo("rows.json"),json.dumps(rows,sort_keys=True))
    print(tag,len(rows),len(written),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old",type=Path)
    cli.add_argument("labels",type=Path)
    cli.add_argument("root",type=Path)
    cli.add_argument("mode",choices=("plan","start","follow","hash"))
    args=cli.parse_args()
    plan(args.old,args.root)
    if args.mode=="hash":
        prepare(args.labels,args.root)
    if args.mode in ("start","follow"):
        archive(args.labels,args.root,args.mode=="start")
