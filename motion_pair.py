"""Choose a competing real detection using frozen appearance. Emit anonymous image triples."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile,ZipInfo
import numpy as np
from PIL import Image

from motion_pool import check,load,digest,image,write
from vision import sha

SHAPE=(224,336)


def patch(img,box):
    crop=Image.fromarray(img[:,:,::-1]).crop(tuple(int(round(x)) for x in box))
    return crop.resize(SHAPE,Image.Resampling.LANCZOS)


def histogram(im):
    a=np.asarray(im)[20:312,32:192].astype(int)//32
    b=a[:,:,0]*64+a[:,:,1]*8+a[:,:,2]
    return np.sqrt(np.bincount(b.ravel(),minlength=512)/b.size)


def as_bytes(im):
    buf=BytesIO()
    im.save(buf,"PNG")
    return buf.getvalue()


def match(ids,vec):
    return [float(vec[ids[0]]@vec[k]) for k in ids[1:]]


def order(pics):
    # Index 0 is the incumbent before the anonymous ordering. Both permutations are queried.
    return sorted([0,1],key=lambda j:(pics[j+1],j))


def choose(ids,deep,hist):
    scores=match(ids,deep)
    best=1+int(np.argmax(scores[1:]))
    pics=[ids[0],ids[1],ids[best+1]]
    return dict(competitor=best-1,ids=pics,order=order(pics),resnet=scores,
                color=match(ids,hist))


def prepare(root,folder,weights):
    import cv2
    from relay_cv import resnet
    cv2.setNumThreads(1)
    inp=folder/"requests.json"
    check(load(folder/"pool_meta.json")["source"]==digest(inp))
    ids={}
    bank={}
    hashes={}
    start=perf_counter()
    for q in load(inp)["requests"]:
        k=q["id"]
        file=folder/"pool"/(k+".json")
        p=load(file)
        check(p["id"]==k)
        hashes[k]=digest(file)
        if not p["alts"] or not p["estimate"]:
            continue
        start_img,stop_img=[image(root,q,i) for i in (0,3)]
        a,b=[p["tracks"][i]["box"] for i in (0,3)]
        views=[patch(start_img,a)]+[patch(stop_img,x) for x in [b]+p["alts"]]
        ids[k]=[]
        for v in views:
            h=sha(as_bytes(v))
            bank[h]=v
            ids[k].append(h)
    check(ids)
    print("input",len(hashes),len(ids),len(bank),flush=True)
    tic=perf_counter()
    hist={k:histogram(v) for k,v in bank.items()}
    deep=resnet(bank,weights)
    pairs={}
    jobs={}
    for k in sorted(ids):
        d=choose(ids[k],deep,hist)
        pics=d["ids"]
        row=[pics[0]]+[pics[i+1] for i in d["order"]]
        h=sha(json.dumps(row).encode())
        check(h not in jobs)
        jobs[h]=row
        pairs[k]=dict(d,job=h)
    archive=folder/"review.zip"
    with ZipFile(archive.with_suffix(".pending"),"w") as z:
        for h in sorted({i for row in jobs.values() for i in row}):
            z.writestr(ZipInfo(h+".png"),as_bytes(bank[h]))
        z.writestr(ZipInfo("jobs.json"),json.dumps(jobs,sort_keys=True))
    temp=archive.with_suffix(".pending")
    if archive.exists():
        check(digest(temp)==digest(archive),"changed image package")
        temp.unlink()
    else:
        temp.replace(archive)
    meta=dict(requests=digest(inp),pool=digest(folder/"pool_meta.json"),rows=hashes,
              weights=digest(weights),archive=digest(archive),code=digest(Path(__file__)),
              extractor=digest(Path(resnet.__code__.co_filename)))
    write(folder/"pairs.json",dict(meta=meta,rows=pairs),True)
    print("seconds",round(perf_counter()-start,2),round(perf_counter()-tic,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","folder","weights"):
        p.add_argument(name,type=Path)
    prepare(**vars(p.parse_args()))
