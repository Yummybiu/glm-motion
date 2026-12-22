"""Label-free joint acceptance features and four anonymized views after remeasurement."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw

from joint_zoom import window
from motion_pool import check, digest, image, load, write
from vision import measure, sha

SIZE = (168, 224)


def levels(old, new, target, h, valid=None):
    """Two mean point residuals in units of endpoint box height. Same support for both."""
    check(h > 0 and old.shape == new.shape == target.shape == (2, 2, 2))
    mask = np.ones((2, 2), dtype=bool) if valid is None else np.asarray(valid, bool)
    check(mask.shape == (2, 2))
    if mask.sum() < 3 or not mask.any(1).all():
        return None
    return [float(np.linalg.norm(x[mask]-target[mask], axis=-1).mean()/h) for x in (old, new)]


def skeletons(row, replacement):
    j = 5 if row["side"] == "left" else 6
    ends = row["tracks"][::3]
    h = sum(t["box"][3]-t["box"][1] for t in ends)/2
    old = np.array([t["joints"] for t in ends], float)[:, [j, j+4], :2]
    new = np.array(replacement, float)[:, [j, j+4], :2]
    check(h > 0 and np.isfinite(old).all() and np.isfinite(new).all())
    return j, h, old, new


def signals(row, replacement, images):
    import cv2
    from flow import consistent
    j, h, old, new = skeletons(row, replacement)
    seq = row["tracks"]
    est = row["estimate"]
    alt = measure([dict(joints=v) for v in replacement], row["side"])
    f = dict(side=row["side"], conf=[s["confidence"] for s in (est, alt)],
             dy=[[s[k]/h for k in ("screen", "body")] for s in (est, alt)],
             flow=None, n=0, length=None, hold=None, linear=None)
    if any(t["joints"] is None for t in seq):
        return f
    xy = np.array([t["joints"] for t in seq], float)[:, :, :2]
    near = xy[1:3, [j, j+4]]
    f["hold"] = levels(old, new, near, h)
    f["linear"] = levels(old, new, 2*near-near[::-1], h)
    # Only the shoulder and wrist are replaced. Keep the original elbow fixed.
    arm = np.linalg.norm(near-xy[1:3, [j+2]], axis=-1)
    elbow = xy[::3, [j+2]]
    f["length"] = [float(np.abs(np.linalg.norm(x-elbow, axis=-1)-arm).mean()/h)
                   for x in (old, new)]
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    flow, ok = zip(*(consistent(gray[a], gray[b], points, h)
                     for a, b, points in ((1, 0, near[0]), (2, 3, near[1]))))
    f["n"] = int(np.sum(ok))
    f["flow"] = levels(old, new, np.array(flow), h, ok)
    return f


def marked(image_bgr, track, side, candidate=None):
    if track["box"] is None:
        return Image.new("RGB", SIZE, (127, 127, 127))
    j = 5 if side == "left" else 6
    x, y, u, v = track["box"]
    z = max(v-y, (u-x)*4/3) * 1.08
    w, h = SIZE
    x0, y0 = round((x+u-z*.75)/2), round((y+v-z)/2)
    x1, y1 = round((x+u+z*.75)/2), round((y+v+z)/2)
    out = Image.fromarray(image_bgr[:, :, ::-1]).crop((x0,y0,x1,y1)).resize(SIZE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(out)
    def point(q, color, r):
        a = round((q[0]-x0)*w/(x1-x0))
        b = round((q[1]-y0)*h/(y1-y0))
        draw.ellipse((a-r,b-r,a+r,b+r), outline=color, width=2)
    point(track["joints"][j+2], "#ffdf00", 4)
    for idx in (j, j+4):
        point(track["joints"][idx], "#00ffff", 6)
        if candidate is not None:
            point(candidate[idx], "#ff40cd", 3)
    return out


def records(folders):
    for folder in folders:
        meta = load(folder/"pool_meta.json")
        check(meta["source"] == digest(folder/"requests.json"))
        for q in load(folder/"requests.json")["requests"]:
            k = q["id"]
            path = folder/"pool"/(k+".json")
            row = load(path)
            check(row["id"] == k and row["side"] == q["side"])
            check(measure(row["tracks"], q["side"]) == row["estimate"])
            if not row["estimate"]:
                yield q, row, None
                continue
            z = load(folder/"zoom"/(k+".json"))
            check(z["id"] == k and z["input"] == digest(path))
            out = z["results"]["upper"]
            check(out["boxes"] == [window(t, q["side"]) for t in row["tracks"][::3]])
            yield q, row, out["joints"]


def build(root, archive, folders):
    import cv2
    cv2.setNumThreads(1)
    index, jobs, bank = {}, {}, {}
    for q, row, replacement in records(folders):
        k = q["id"]
        check(k not in index)
        index[k] = None
        if replacement is None:
            continue
        views = [image(root, q, i) for i in range(4)]
        f = signals(row, replacement, views)
        hashes = []
        for i, im in enumerate(views):
            b = BytesIO()
            cand = replacement[i//3] if i in (0, 3) else None
            marked(im, row["tracks"][i], q["side"], cand).save(b, format="PNG")
            payload = b.getvalue()
            hashes.append(sha(payload))
            bank[hashes[-1]] = payload
        job = dict(pics=hashes, facts=f)
        key = sha(json.dumps(job, sort_keys=True, allow_nan=False).encode())
        check(key not in jobs)
        jobs[key] = job
        index[k] = key
        if len(jobs) % 50 == 0:
            print(len(index), len(jobs), flush=True)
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
    write(archive.with_suffix(".index.json"), dict(keys=index, code=digest(Path(__file__)),
          archive=digest(archive), sources=[digest(d/"requests.json") for d in folders]), True)
    print("complete", len(index), len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    build(**vars(p.parse_args()))
