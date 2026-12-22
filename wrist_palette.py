"""Sensitivity check. Preserve every marked location while exchanging the marker colors."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageColor

from motion_pool import check, digest, load, write
from vision import sha
from wrist_glm import unpack
from wrist_views import PEOPLE, WRISTS

SWAPS=((1,0),(0,1),(1,1))


def exchange(rgb,guide,people,wrists):
    result=np.array(rgb)
    dots=np.asarray(guide)
    for flag,palette in ((people,PEOPLE),(wrists,WRISTS)):
        if not flag:
            continue
        for i,c in enumerate(palette):
            mask=(dots==ImageColor.getrgb(c)).all(2)
            check(np.array_equal(result[mask],dots[mask]))
            result[mask]=ImageColor.getrgb(palette[1-i])
    return Image.fromarray(result)


def build(work):
    jobs,bank=unpack(work/"wrists.zip")
    source=load(work/"views.json")
    maps, more, data={},{},{}
    for k,v in source["keys"].items():
        orig=jobs[v["h"]]
        maps[k]=[]
        for p,w in SWAPS:
            pics=[]
            for z in (0,2):
                rgb,dots=[bank[h] for h in orig["pics"][z:z+2]]
                im=exchange(rgb,dots,p,w)
                b=BytesIO()
                im.save(b,format="PNG")
                payload=b.getvalue()
                pics.append(sha(payload))
                data[pics[-1]]=payload
            # RGB only. Pair entries duplicated to keep the input schema unchanged.
            spec=dict(side=orig["side"],pics=[pics[0],pics[0],pics[1],pics[1]])
            h=sha(json.dumps(spec,sort_keys=True).encode())
            check(h not in more)
            more[h]=spec
            maps[k].append(dict(h=h,person=p,swap=v["swap"]^w))
    archive=work/"palette.zip"
    tmp=archive.with_suffix(".pending")
    with ZipFile(tmp,"w") as z:
        for h,raw in sorted(data.items()):
            z.writestr(ZipInfo(h+".png"),raw)
        z.writestr(ZipInfo("jobs.json"),json.dumps(more,sort_keys=True))
    if archive.exists():
        check(digest(archive)==digest(tmp))
        tmp.unlink()
    else:
        tmp.replace(archive)
    write(work/"palette_map.json",dict(archive=digest(archive),code=digest(Path(__file__)),
          source=digest(work/"views.json"),keys=maps),True)
    print(len(more),len(data),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    build(**vars(p.parse_args()))
