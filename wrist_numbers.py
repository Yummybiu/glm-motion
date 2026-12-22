"""Add the same numeric point array to both target prompts. Never read the answer key."""
import argparse
import json
from pathlib import Path
from zipfile import ZipInfo, ZipFile

from motion_pool import check, digest, load, write
from vision import sha


def format_points(q, swap):
    def xy(p):
        return "("+",".join(f"{v:.3f}" for v in p)+")"
    rows=["坐标按(x,y)像素表示，左上为原点，向右、向下为正。"]
    for phase,name,order in (("prior","前图","头肩肘腕"),("current","后图","头肩肘")):
        for i,color in enumerate(("青","橙")):
            rows.append(name+color+order+"依次为"+" ".join(map(xy,q[phase][i]))+"。")
    rows.append("后图粉圈"+xy(q["candidates"][swap])+"，绿圈"+xy(q["candidates"][1-swap])+"。")
    return "".join(rows)


def build(work):
    views=load(work/"views.json")
    check(views["archive"]==digest(work/"wrists.zip") and views["inputs"]==digest(work/"tasks.json"))
    tasks=load(work/"tasks.json")
    keys,more={},{}
    archive=work/"numbers.zip"
    tmp=archive.with_suffix(".pending")
    with ZipFile(work/"wrists.zip") as src, ZipFile(tmp,"w") as dst:
        raw=json.loads(src.read("jobs.json"))
        for k,v in views["keys"].items():
            item=dict(**raw[v["h"]],numbers=format_points(tasks[k],v["swap"]))
            h=sha(json.dumps(item,sort_keys=True).encode())
            keys[k]=dict(h=h,swap=v["swap"])
            more[h]=item
        for n in sorted(src.namelist()):
            if n.endswith(".png"):
                dst.writestr(ZipInfo(n),src.read(n))
        dst.writestr(ZipInfo("jobs.json"),json.dumps(more,sort_keys=True))
    if archive.exists():
        check(digest(archive)==digest(tmp))
        tmp.unlink()
    else:
        tmp.replace(archive)
    write(work/"numbers_map.json",dict(keys=keys,archive=digest(archive),
          source=digest(work/"views.json"),code=digest(Path(__file__))),True)
    print(len(keys),"pairs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    build(**vars(p.parse_args()))
