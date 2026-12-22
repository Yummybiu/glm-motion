"""Follow-up after reviewing the first results. Route disagreements without using answers."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image, ImageDraw

from accept_glm import unpack
from accept_inputs import records, SIZE
from motion_pool import check, digest, image, load, write
from vision import sha


def disagree(f):
    return bool(np.any(np.sign(f["dy"][0]) != np.sign(f["dy"][1])))


def draw_view(frame, t, side, replacement, flip):
    if t["box"] is None:
        return Image.new("RGB", SIZE, (127,)*3)
    j = 5 if side == "left" else 6
    x, y, u, v = t["box"]
    z = max(v-y, (u-x)*4/3)*1.08
    x0, y0 = round((x+u-z*.75)/2), round((y+v-z)/2)
    x1, y1 = round((x+u+z*.75)/2), round((y+v+z)/2)
    out = Image.fromarray(frame[:, :, ::-1]).crop((x0,y0,x1,y1)).resize(SIZE, Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(out)
    def point(q, c):
        a, b = round((q[0]-x0)*SIZE[0]/(x1-x0)), round((q[1]-y0)*SIZE[1]/(y1-y0))
        pen.ellipse((a-4,b-4,a+4,b+4), outline=c, width=2)
    point(t["joints"][j+2], "#ffdf00")
    for i in (j, j+4):
        if replacement is None:
            point(t["joints"][i], "#ffffff")
        else:
            pair = [t["joints"][i], replacement[i]]
            point(pair[flip], "#00ffff")
            point(pair[1-flip], "#ff40cd")
    return out


def build(root, work):
    import cv2
    cv2.setNumThreads(1)
    bank, jobs, index = {}, {}, {}
    for name, ds in (("old", ("legacy", "new", "long")), ("fresh", ("fresh",))):
        archive = work/("accept_"+name+".zip")
        idx = load(archive.with_suffix(".index.json"))
        check(idx["archive"] == digest(archive))
        data, _ = unpack(archive)
        for q, row, replacement in records([work/d for d in ds]):
            if replacement is None:
                continue
            k = q["id"]
            facts = data[idx["keys"][k]]["facts"]
            if not disagree(facts):
                continue
            views = [image(root, q, i) for i in range(4)]
            pics = []
            for flip in (0, 1):
                for i, frame in enumerate(views):
                    rep = replacement[i//3] if i in (0, 3) else None
                    marked = draw_view(frame, row["tracks"][i], q["side"], rep, flip)
                    b = BytesIO()
                    marked.save(b, format="PNG")
                    raw = b.getvalue()
                    pics.append(sha(raw))
                    bank[pics[-1]] = raw
            job = dict(pics=pics, facts=facts)
            key = sha(json.dumps(job, sort_keys=True, allow_nan=False).encode())
            check(key not in jobs and k not in index)
            jobs[key], index[k] = job, key
    archive = work/"accept_blind.zip"
    temp = archive.with_suffix(".pending")
    with ZipFile(temp,"w") as z:
        for k,v in sorted(bank.items()):
            z.writestr(ZipInfo(k+".png"), v)
        z.writestr(ZipInfo("jobs.json"), json.dumps(jobs, sort_keys=True, allow_nan=False))
    if archive.exists():
        check(digest(temp) == digest(archive))
        temp.unlink()
    else:
        temp.replace(archive)
    write(archive.with_suffix(".index.json"), dict(keys=index, code=digest(Path(__file__)),
          archive=digest(archive)), True)
    print("disagreements", len(index), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root", "work"):
        p.add_argument(f, type=Path)
    build(**vars(p.parse_args()))
