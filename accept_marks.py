"""Retain all circles and replace the rest by gray. Reuse the exact pixels-only prompt."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo
from PIL import Image

import accept_blind as blind
from accept_glm import require, sha


def markers(size, track, side, replacement, flip):
    import numpy as np
    from accept_blind_input import draw_view
    if track["box"] is None:
        return Image.new("RGB", size, (127,)*3)
    # A zero image stays black under padding and interpolation. Drawing happens after resizing.
    canvas = np.zeros((1,1,3), np.uint8)
    pts = np.array(draw_view(canvas, track, side, replacement, flip))
    pts[~pts.any(axis=2)] = 127
    return Image.fromarray(pts)


def build(work):
    import numpy as np
    from accept_inputs import records
    from motion_pool import digest, load, write
    idx = load(work/"accept_blind.index.json")["keys"]
    jobs, images = blind.unpack(work/"accept_blind.zip")
    result, bank, table = {}, {}, {}
    for q, row, rep in records([work/d for d in ("legacy","new","long","fresh")]):
        k = q["id"]
        if k not in idx:
            continue
        job = jobs[idx[k]]
        pics = []
        for n, key in enumerate(job["pics"]):
            i = n%4
            orig = images[key]
            crop = rep[i//3] if i in (0,3) else None
            im = markers(orig.size, row["tracks"][i], q["side"], crop, n//4)
            mask = (np.asarray(im) != 127).any(2)
            require(np.array_equal(np.asarray(im)[mask], np.asarray(orig)[mask]))
            b = BytesIO()
            im.save(b, format="PNG")
            payload = b.getvalue()
            pics.append(sha(payload))
            bank[pics[-1]] = payload
        obj = dict(pics=pics, facts=job["facts"])
        h = sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())
        require(h not in result)
        result[h], table[k] = obj, h
    require(set(table) == set(idx))
    archive = work/"accept_marks.zip"
    temp = archive.with_suffix(".pending")
    with ZipFile(temp,"w") as z:
        for k,v in sorted(bank.items()):
            z.writestr(ZipInfo(k+".png"), v)
        z.writestr(ZipInfo("jobs.json"), json.dumps(result, sort_keys=True, allow_nan=False))
    if archive.exists():
        require(digest(temp) == digest(archive))
        temp.unlink()
    else:
        temp.replace(archive)
    write(archive.with_suffix(".index.json"), dict(keys=table, archive=digest(archive),
          code=digest(Path(__file__))), True)
    print("checked views", 8*len(table), flush=True)


def run(model, archive, output):
    modes = blind.MODES
    try:
        blind.MODES = ("pixels",)
        blind.run(model, archive, output)
    finally:
        blind.MODES = modes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    make = sub.add_parser("build")
    make.add_argument("work", type=Path)
    make.set_defaults(fn=build)
    infer = sub.add_parser("run")
    for f in ("model","archive","output"):
        infer.add_argument(f, type=Path)
    infer.set_defaults(fn=run)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
