"""Freeze pre-action input. Do not open reference annotations or any new measurements."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw

from motion_decide import interrupted
from motion_pair import as_bytes, patch, SHAPE
from motion_pool import check, digest, image, load, write
from vision import measure, sha


def features(row, pair, flow):
    est = row["estimate"]
    if not est:
        return None
    ends = row["tracks"][::3]
    h = sum(t["box"][3]-t["box"][1] for t in ends)/2
    check(h > 0 and row["risk"]["status"] == "answered")
    f = dict(side=row["side"], flow=row["risk"]["flow"],
             dy=[est[key]/h for key in ("screen", "body")],
             confidence=est["confidence"], alternative=bool(pair))
    if pair:
        idx = pair["competitor"]+1
        for name in ("color", "resnet"):
            f[name] = [pair[name][i] for i in (0, idx)]
        f.update(points=flow["n"], support=flow["support"][0], cut=interrupted(flow))
    else:
        f.update(points=0, support=0, cut=False, color=[0., 0.], resnet=[0., 0.])
    return f


def marked(im, track, side):
    k = 5 if side == "left" else 6
    x, y, u, v = [round(a) for a in track["box"]]
    out = patch(im, track["box"])
    draw = ImageDraw.Draw(out)
    for j, c in zip((k, k+2, k+4), ("#00ffff", "#ffdf00", "#ff3050")):
        a, b, _ = track["joints"][j]
        r = round((a-x)*SHAPE[0]/(u-x))
        s = round((b-y)*SHAPE[1]/(v-y))
        draw.ellipse((r-5, s-5, r+5, s+5), outline=c, width=2)
    return out


def build(root, folders, dest):
    import cv2
    cv2.setNumThreads(1)
    jobs, index, bank, sources = {}, {}, {}, {}
    for folder in folders:
        meta = load(folder/"pairs.json")
        check(meta["meta"]["requests"] == digest(folder/"requests.json"))
        sources[folder.name] = digest(folder/"pairs.json")
        for q in load(folder/"requests.json")["requests"]:
            k = q["id"]
            path = folder/"pool"/(k+".json")
            check(k not in index and digest(path) == meta["meta"]["rows"][k])
            row = load(path)
            check(row["id"] == k and row["side"] == q["side"])
            check(measure(row["tracks"], q["side"]) == row["estimate"])
            pair = meta["rows"].get(k)
            check(bool(pair) == bool(row["alts"] and row["estimate"]))
            # Only pre-existing motion of the old box is used. Never use a candidate pose.
            flow = load(folder/"poses"/(k+".json"))["flow"] if pair else None
            f = features(row, pair, flow)
            if f is None:
                index[k] = None
                continue
            start, end = [image(root, q, t) for t in (0, 3)]
            views = [marked(im, t, q["side"]) for im, t in zip((start,end), row["tracks"][::3])]
            views.append(patch(end, row["alts"][pair["competitor"]]) if pair else
                         Image.new("RGB", SHAPE, (127,127,127)))
            hashes = []
            for img in views:
                b = as_bytes(img)
                h = sha(b)
                bank[h] = b
                hashes.append(h)
            job = dict(pics=hashes, facts=f)
            key = sha(json.dumps(job, sort_keys=True, allow_nan=False).encode())
            check(key not in jobs)
            jobs[key] = job
            index[k] = key
        print(folder.name, len(index), len(jobs), flush=True)
    archive = dest/"route.zip"
    dest.mkdir(exist_ok=True, parents=True)
    temp = archive.with_suffix(".pending")
    with ZipFile(temp, "w") as z:
        for h, data in sorted(bank.items()):
            z.writestr(ZipInfo(h+".png"), data)
        z.writestr(ZipInfo("jobs.json"), json.dumps(jobs, sort_keys=True, allow_nan=False))
    if archive.exists():
        check(digest(temp) == digest(archive))
        temp.unlink()
    else:
        temp.replace(archive)
    write(dest/"route_index.json", dict(ids=index, source=sources, archive=digest(archive),
         script=digest(Path(__file__))), True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    run = vars(p.parse_args())
    build(**run)
