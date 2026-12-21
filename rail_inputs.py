"""Prepare history-free single-event evidence. Identifiers and targets live only in key.json."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from contact_track import read, require, save
from evidence_glm import sha
from rail_pairs import tasks, select
from position_inputs import trace

SIZE = (560, 315)
N = 17
MODES = ("rgb", "point", "axis", "path", "shuffle", "only", "diagram", "scalar")
ORDER = tuple((7*i+3) % N for i in range(N))


def sample_hand(path, start, stop):
    """Use image names, never line offsets. Return actual interior samples, not interpolation."""
    times = [round(start+(stop-start)*i/(N+1)) for i in range(1, N+1)]
    require(start < min(times) and max(times) < stop and len(set(times)) == N)
    return hand_rows(path, times)


def hand_rows(path, times):
    lookup = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or not Path(row[0]).stem.isdigit():
                continue
            t = int(Path(row[0]).stem)
            if t not in times:
                continue
            require(t not in lookup and len(row) == 105)
            hands = np.asarray(row[1:], float).reshape(2, 26, 2)
            def centre(points):
                p = points[[5, 10]]
                if not np.isfinite(p).all() or not (p != 0).any(axis=1).all():
                    return None
                if (p < 0).any() or (p >= [1280, 720]).any():
                    return None
                return np.floor((p.mean(axis=0)+.5)*SIZE/[1280, 720]).astype(int).tolist()
            lookup[t] = [centre(hand) for hand in hands]
    return [lookup.get(t, [None, None]) for t in times], len(lookup)


def signed(point, axis, path=None):
    """Projection in pitches. Positive supports the front fastening site."""
    if point is None or axis is None:
        return None
    p = np.asarray(point, float)
    b = np.asarray(axis["b"], float)
    u = b-axis["a"]
    unit = np.linalg.norm(u)/axis["pitch"]
    require(unit > 0 and axis["side"] in ("base", "rail"))
    if path is not None:
        near = [p]
        for frame in path[-2:]:
            visible = [np.asarray(v, float) for v in frame if v is not None]
            if visible:
                v = min(visible, key=lambda x: np.linalg.norm(x-p))
                if np.linalg.norm(v-p) <= 1.5*unit:
                    near.append(v)
        p = np.median(near, axis=0)
    d = float((p-b) @ u / (u @ u) * axis["pitch"])
    return round((1.5-d)*(1 if axis["side"] == "base" else -1), 4)


def point_ok(v):
    return isinstance(v, list) and len(v) == 2 and all(
        type(i) is int and 0 <= i < lim for i, lim in zip(v, SIZE))


def check_mark(m):
    require(set(m) == {"mask", "point", "axis"})
    require(m["point"] is None or point_ok(m["point"]))
    a = m["axis"]
    if a is not None:
        require(set(a) == {"side", "a", "b", "pitch"} and a["side"] in ("rail", "base"))
        require(all(point_ok(a[j]) for j in ["a", "b"]) and a["a"] != a["b"])
        require(a["pitch"] in ([1, 2, 3] if a["side"] == "rail" else [1]))
    box = m["mask"]
    if box is not None:
        require(point_ok(box[:2]) and point_ok(box[2:]) and box[0] < box[2] and box[1] < box[3])
        for v in [m["point"]]+([a["a"], a["b"]] if a else []):
            require(not v or not (box[0] <= v[0] <= box[2] and box[1] <= v[1] <= box[3]))


def visual(img, point, axis):
    pic = img.copy()
    draw = ImageDraw.Draw(pic)
    if axis:
        draw.line((tuple(axis["a"]), tuple(axis["b"])), fill="white", width=4)
        for v, c in [(axis["a"], "#2060ff"), (axis["b"], "#00ffec")]:
            ring(draw, v, 7, outline="black", width=5)
            ring(draw, v, 6, outline=c, width=4)
    if point:
        ring(draw, point, 10, outline="black", width=5)
        ring(draw, point, 9, outline="yellow", width=3)
    return pic


def ring(draw, p, radius, **kw):
    x, y = p
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), **kw)


def paths(xy):
    img = Image.new("RGB", SIZE, "#202020")
    draw = ImageDraw.Draw(img)
    for i, row in enumerate(xy):
        for j, p in enumerate(row):
            if p is None:
                continue
            value = int(70+185*i/(N-1))
            c = (value, value//2, 0) if j == 0 else (0, value, value)
            if i and xy[i-1][j] is not None:
                draw.line((tuple(xy[i-1][j]), tuple(p)), c, width=3)
            ring(draw, p, 3+int(i==N-1)*3, fill=c)
    return img


def bundle(base, mark, path, emit):
    point, axis = mark["point"], mark["axis"]
    raw = emit(base)
    p_img = emit(visual(base, point, None))
    g_img = emit(visual(base, point, axis))
    blank = emit(visual(Image.new("RGB", SIZE, "#202020"), point, axis))
    other = [path[i] for i in ORDER]
    route, scrambled = emit(paths(path)), emit(paths(other))
    return {
        "rgb": dict(images=[raw]),
        "point": dict(images=[p_img], point=point),
        "axis": dict(images=[g_img], point=point, axis=axis),
        "path": dict(images=[g_img, route], point=point, axis=axis, path=path),
        "shuffle": dict(images=[g_img, scrambled], point=point, axis=axis, path=other),
        "only": dict(images=[route], path=path),
        "diagram": dict(images=[blank], point=point, axis=axis),
        "scalar": dict(images=[g_img], point=point, axis=axis, distance=signed(point, axis))
    }


def build(labels, root, earlier=False):
    plan = read(root/"plan.json")
    require(plan == select(labels))
    marks = read(root/"marks.json")
    frames, jobs, key, seen = {}, {}, [], set()

    def emit(img):
        b = BytesIO()
        img.save(b, "PNG")
        raw = b.getvalue()
        h = sha(raw)
        frames[h] = raw
        return h

    rows = tasks(plan)
    if earlier:
        rows = rows[:2*len(plan["blocks"])]
    for i, r in enumerate(rows):
        folder = labels/r["name"]
        t, u = r["times"]
        if i < 2*len(plan["blocks"]):
            states = trace(folder)[2]
            require([s[5:7] for k, s in states if k < t][-1] == (0, 0))
            require(sum([s[5:7] for k, s in states if k < u][-1]) == 1)
        if earlier:
            t, u = t-6, u-6
        mid, valid = sample_hand(folder/"hands.csv", t, u)
        for idx, stamp in enumerate((t, u)):
            x = folder/"rgb"/f"{stamp:06d}.jpg"
            k = sha(x.read_bytes())
            require(k not in seen)
            seen.add(k)
            mark = marks[k]
            check_mark(mark)
            with Image.open(x) as im:
                require(im.size == (1280, 720))
                base = im.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
            if mark["mask"]:
                ImageDraw.Draw(base).rectangle(mark["mask"], fill="#666666")
            directions = mid if idx else mid[::-1]
            pack = bundle(base, mark, directions, emit)
            require(tuple(pack) == MODES)
            job = sha(json.dumps(pack, sort_keys=True).encode())
            require(job not in jobs)
            jobs[job] = pack
            key.append(dict(job=job, source=k, pair=i, end=idx, matched=valid,
                            target=int(r["order"][idx]), person=r["person"]))
    require(seen == set(marks))
    dest = root/"bundle.zip"
    with zipfile.ZipFile(dest.with_suffix(".pending"), "w") as z:
        for name, data in [("jobs.json", json.dumps(jobs, sort_keys=True).encode())]+[
                (h+".png", data) for h, data in sorted(frames.items())]:
            z.writestr(zipfile.ZipInfo(name), data)
    tmp = dest.with_suffix(".pending")
    require(not dest.exists() or dest.read_bytes() == tmp.read_bytes(), "refusing to replace a different bundle")
    tmp.replace(dest)
    save(root/"key.json", dict(events=key, archive=sha(dest.read_bytes()), earlier=earlier,
                               plan=sha((root/"plan.json").read_bytes()), marks=sha((root/"marks.json").read_bytes())))
    print(len(jobs), len(frames), sha(dest.read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--earlier", action="store_true")
    a = p.parse_args()
    build(a.labels, a.root, a.earlier)
