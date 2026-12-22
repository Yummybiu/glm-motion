"""Create two immutable marked views per trial, with a pixel-matched dots-only control."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw

from motion_pool import check, load, digest, write
from vision import sha
from wrist_tools import read_pair

PEOPLE = ("#00e5ff", "#ff9a18")
WRISTS = ("#ff3caa", "#76ff35")


def draw(view, q, t, swap):
    out=view.copy()
    p=ImageDraw.Draw(out)
    def circle(pt, r, c):
        x,y=map(round,pt)
        p.ellipse((x-r-1,y-r-1,x+r+1,y+r+1),outline="black",width=5)
        p.ellipse((x-r,y-r,x+r,y+r),outline=c,width=3)
    for i,chain in enumerate(q["prior" if t==0 else "current"]):
        c=PEOPLE[i]
        links=list(map(tuple,chain[1:]))
        p.line(links,fill="black",width=5)
        p.line(links,fill=c,width=2)
        for j,v in enumerate(chain):
            circle(v,10 if j==0 else 6,c)
    if t:
        for i,pt in enumerate(q["candidates"]):
            circle(pt,9,WRISTS[i^swap])
    return out


def build(work):
    frozen=load(work/"frozen.json")
    check(frozen["hashes"]["tasks"]==digest(work/"tasks.json"))
    jobs,bank,keys={},{},{}
    for key,q in load(work/"tasks.json").items():
        check(set(q)=={"side","prior","current","candidates","pics"})
        # Randomize which candidate is pink, independent of ground truth.
        swap = int(key[0],16)%2
        refs=[]
        for t,im in enumerate(read_pair(work,q)):
            check(im.size==(392,392))
            original=draw(im,q,t,swap)
            marked=draw(Image.new("RGB",im.size,(127,)*3),q,t,swap)
            mask=(np.asarray(marked)!=127).any(2)
            check(np.array_equal(np.asarray(original)[mask],np.asarray(marked)[mask]))
            for view in (original,marked):
                b=BytesIO()
                view.save(b,format="PNG")
                h=sha(b.getvalue())
                bank[h]=b.getvalue()
                refs.append(h)
        spec=dict(side=q["side"],pics=refs)
        h=sha(json.dumps(spec,sort_keys=True).encode())
        check(h not in jobs)
        jobs[h]=spec
        keys[key]=dict(h=h,swap=swap)
    archive=work/"wrists.zip"
    tmp=archive.with_suffix(".pending")
    with ZipFile(tmp,"w") as z:
        for h,b in sorted(bank.items()):
            z.writestr(ZipInfo(h+".png"),b)
        z.writestr(ZipInfo("jobs.json"),json.dumps(jobs,sort_keys=True))
    if archive.exists():
        check(digest(archive)==digest(tmp))
        tmp.unlink()
    else:
        tmp.replace(archive)
    write(work/"views.json",dict(code=digest(Path(__file__)),inputs=digest(work/"tasks.json"),
          archive=digest(archive),keys=keys),True)
    print("trials",len(keys),"images",len(bank),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    build(**vars(p.parse_args()))
