"""Freeze every previous automatic proposal. The inference archive has no private action key."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo
from PIL import Image, ImageDraw, ImageFont

from contact_track import read, save, require
from couple_cv import location
from evidence_glm import sha
from entity_glm import uid, unpack
from reveal_cv import digest, follow
from reveal_plan import SLOTS, raw, routes

FILES = ("plan.json","hashes.json","observations.json","direct.json")
PILOT = ("18","21")


def index(prior):
    spec = read(prior/"plan.json")
    observations = read(prior/"observations.json")
    direct = read(prior/"direct.json")
    locked = read(prior/"locked.json")
    meta = {f:digest(prior/f) for f in FILES}
    for k in ("plan","hashes"):
        require(locked[k+".json"] == meta[k+".json"] == observations["meta"][k])
    require(direct["source"]==meta["observations.json"])
    for f,d in (("reveal_direct",direct["code"]), ("reveal_cv",observations["meta"]["reader"])):
        require(digest(Path(__file__).with_name(f+".py"))==d)
    require(set(spec["jobs"]) == set(direct["rows"]) == set(observations["rows"]))
    key, jobs = {},{}
    for h,j in spec["jobs"].items():
        obs,cs = observations["rows"][h],direct["rows"][h]
        require(set(cs)==set(SLOTS))
        first = obs["first"]
        path = (first,follow(first,obs["slots"][first],"cv"))
        require(path[1] in routes(first))
        slots = {}
        for m in SLOTS:
            frames = [obs["base"][1], obs["slots"][m]["png"]]
            items = []
            for p in cs[m]:
                row = dict(frames=frames,point=p["point"])
                i = uid(row)
                require(jobs.setdefault(i,row)==row)
                items.append(dict(id=i,**p))
            require(len(items)<=2 and len({x["id"] for x in items})==len(items))
            slots[m]=items
        key[h]=dict(k=j["k"],s=j["s"],person=spec["pool"][j["k"]].get("person",j["k"].split("_")[0]),
                    cv=list(path), base=location(j["pair"],"both",j["axis"]),slots=slots)
    return dict(meta=meta,events=key),jobs


def archive(prior,labels,root):
    key,jobs = index(prior)
    plan, hashes = read(prior/"plan.json")["jobs"],read(prior/"hashes.json")
    observed = read(prior/"observations.json")["rows"]
    require(not (root/"locked.json").exists(),"Already locked")
    save(root/"key.json",key)
    seen = set()
    with ZipFile(root/"input.zip","w") as z:
        for h,event in key["events"].items():
            j = plan[h]
            frames = [(j["base"][1],j["frames"][1],observed[h]["base"][1])]
            frames += [(j["when"][m],hashes[h][m],observed[h]["slots"][m]["png"])
                       for m in SLOTS if event["slots"][m]]
            if len(frames)==1:
                continue
            for t,d,png in frames:
                if png in seen:
                    continue
                check,im = raw(labels,j["k"],t)
                buf=BytesIO()
                im.save(buf,"PNG")
                require(check==d and png==sha(buf.getvalue()))
                z.writestr(ZipInfo(png+".png"),buf.getvalue())
                seen.add(png)
        z.writestr(ZipInfo("jobs.json"),json.dumps(jobs,sort_keys=True))
    print(len(jobs),"points",len(seen),"images",flush=True)


def grouping(jobs):
    groups = {}
    for k,r in jobs.items():
        groups.setdefault(tuple(r["frames"]),[]).append(k)
    return [sorted(groups[g]) for g in sorted(groups,key=lambda g:sha(repr(g).encode()))]


def boards(root):
    jobs,bank = unpack(root/"input.zip")
    groups = grouping(jobs)
    save(root/"order.json",groups)
    font = ImageFont.load_default(size=17)
    for i in range(0,len(groups),12):
        grid = Image.new("RGB",(3*420,4*258),"#111111")
        for j,g in enumerate(groups[i:i+12]):
            pos=(j%3*420,j//3*258)
            pic=bank[jobs[g[0]]["frames"][1]].resize((420,236),Image.Resampling.LANCZOS)
            draw=ImageDraw.Draw(pic)
            for color,h in zip(("#00eeff","#feea00"),g):
                x,y=[int(round(a*.75)) for a in jobs[h]["point"]]
                draw.ellipse((x-9,y-9,x+9,y+9),outline=color,width=2)
            grid.paste(pic,(pos[0],pos[1]+22))
            ImageDraw.Draw(grid).text(pos,str(i+j)+("  cyan + yellow" if len(g)>1 else "  cyan"),
                                     fill="white",font=font)
        grid.save(root/("read%02d.jpg"%(i//12)),quality=95)


def lock(root):
    jobs,_ = unpack(root/"input.zip")
    grades = read(root/"marks.json")
    require(set(grades)==set(jobs) and all(v in ("rig","paper","loose","other","unknown")
                                           for v in grades.values()))
    require(read(root/"order.json")==grouping(jobs))
    codes = {f:digest(root/f) for f in ("key.json","input.zip","marks.json","order.json")}
    if (root/"locked.json").exists():
        require(read(root/"locked.json")==codes)
    else:
        save(root/"locked.json",codes)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("prior","labels","root"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--lock",action="store_true")
    args=cli.parse_args()
    if args.lock:
        lock(args.root)
    else:
        archive(args.prior,args.labels,args.root)
        boards(args.root)
