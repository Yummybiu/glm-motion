"""Build fixed-cost assembly views. Private index and label-free inference packets are separate."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from evidence_glm import sha, write
from procedure_audit import ensure, read_zip, rows

STEPS = {27: "front", 28: "front", 30: "rear", 31: "rear"}
OFFSETS = (0, 4, 8)
SIZE = (448, 252)
WIDTH, HEIGHT = 1280, 720
BOX_W, BOX_H = 768, 432
MID = (640., 360.)
POLICIES = ("full", "center", "hand", "swap", "joint", "joint_center",
            "hold", "linear", "repeat", "no_hand_region")


def pairs(archive, root, check=False):
    dirs = {p.parent.name: p.parent for p in root.rglob("PSR_labels_with_errors.csv")}
    index = {}
    with zipfile.ZipFile(archive) as z:
        for split in (("test",) if check else ("train", "val")):
            for clip in sorted({r[0] for r in rows(read_zip(z, split+".csv"))}):
                folder = dirs[clip]
                labels = rows((folder/"PSR_labels_with_errors.csv").read_text(encoding="utf-8-sig"))
                cases = [(int(Path(r[0]).stem), int(r[1])) for r in labels if int(r[1]) in STEPS]
                if len({STEPS[i] for _, i in cases}) < 2:
                    continue
                ensure(len(cases) == 2 and cases[0][0]+8 < cases[1][0], "Ambiguous steps")
                history = rows((folder/"PSR_labels_raw.csv").read_text(encoding="utf-8-sig"))
                for pos, (t, j) in enumerate(cases):
                    ensure(any(int(Path(r[0]).stem) == t and int(r[j//3+1]) == (1 if j % 3 == 0 else -1)
                               for r in history), "Step/state disagreement")
                    token = sha(f"wheel-v1/{clip}/{t}".encode())[:16]
                    ensure(token not in index, "ID collision")
                    index[token] = dict(clip=clip, person=clip.split("_")[0], split=split, slot=pos,
                                        step=j, side=STEPS[j], time=t, folder=folder)
    return index


def points(r):
    coords = np.asarray(r[1:], dtype=np.float64).reshape(2, 26, 2)
    result = []
    for hand in coords:
        valid = (np.isfinite(hand).all(axis=1) & (hand != 0).any(axis=1) &
                 (hand[:, 0] >= 0) & (hand[:, 0] < WIDTH) & (hand[:, 1] >= 0) & (hand[:, 1] < HEIGHT))
        result.append(np.median(hand[valid], axis=0).tolist() if valid.sum() >= 13 else None)
    return result


def center(hands):
    visible = [a for a in hands if a is not None]
    return np.mean(visible, axis=0).tolist() if visible else None


def box(loc):
    x, y = MID if loc is None else loc
    x0 = min(max(int(round(x-BOX_W/2)), 0), WIDTH-BOX_W)
    y0 = min(max(int(round(y-BOX_H/2)), 0), HEIGHT-BOX_H)
    return (x0, y0, x0+BOX_W, y0+BOX_H)


def forecast(by_frame, now, horizon=2):
    """Both competitors see only t-4 and t-2, never t. Unit is a frame at 10 Hz."""
    start = now-horizon
    a, b = by_frame[start-horizon], by_frame[start]
    hold = center(b)
    pred = []
    for old, last in zip(a, b):
        if old is None or last is None:
            pred.append(last)
        else:
            pred.append((2*np.asarray(last) - old).tolist())
    return hold, center(pred)


def render(rgb, roi, mode):
    if mode == "full":
        return rgb.resize(SIZE, Image.Resampling.LANCZOS)
    if mode == "no_hand_region":
        masked = rgb.copy()
        masked.paste((127, 127, 127), roi)
        return masked.resize(SIZE, Image.Resampling.LANCZOS)
    local = rgb.crop(roi)
    if mode.startswith("joint"):
        # Each panel gets 12x6=72 tokens. Keep aspect by padding each 336x168 panel.
        def panel(pic):
            res = Image.new("RGB", (336, 168), (127,)*3)
            pic = pic.resize((298, 168), Image.Resampling.LANCZOS)
            res.paste(pic, (19, 0))
            return res
        joined = Image.new("RGB", (336, 336))
        joined.paste(panel(rgb), (0, 0))
        joined.paste(panel(local), (0, 168))
        return joined
    return local.resize(SIZE, Image.Resampling.LANCZOS)


def bundle(archive, root, out, check=False):
    out.mkdir(parents=True, exist_ok=True)
    index = pairs(archive, root, check)
    ensure(len(index) == (38 if check else 60), "Unexpected number of pairs")
    mapping, queue = {}, {}
    with zipfile.ZipFile(out/"views.zip", "x") as z:
        for clip in sorted({v["clip"] for v in index.values()}):
            names = [k for k, v in index.items() if v["clip"] == clip]
            ensure(len(names) == 2, "Wrong pair size")
            folder = index[names[0]]["folder"]
            times = {t for k in names for d in OFFSETS for t in
                     range(index[k]["time"]+d-4, index[k]["time"]+d+1)}
            with (folder/"hands.csv").open(encoding="utf-8-sig", newline="") as fp:
                hands = {int(Path(r[0]).stem): points(r) for r in csv.reader(fp)
                         if r and int(Path(r[0]).stem) in times}
            ensure(set(hands) == times, "Missing hand rows")
            for tag, donor in (names, names[::-1]):
                row = {k: v for k, v in index[tag].items() if k != "folder"}
                t, other = row["time"], index[donor]["time"]
                row.update(frames=[], views={k: [] for k in POLICIES})
                for offset in OFFSETS:
                    f = t+offset
                    raw = (folder/"rgb"/f"{f:06}.jpg").read_bytes()
                    rgb = Image.open(io.BytesIO(raw)).convert("RGB")
                    ensure(rgb.size == (WIDTH, HEIGHT), "Source resolution changed")
                    loc, swap = center(hands[f]), center(hands[other+offset])
                    hold, line = forecast(hands, f)
                    where = dict(hold=hold, linear=line, hand=loc, swap=swap)
                    bounds = {k: box(where.get(k)) for k in ("center", "hand", "swap", "hold", "linear")}
                    row["frames"].append(dict(frame=f, sha=sha(raw), hands=hands[f], target=loc,
                                              hold=hold, linear=line, bounds=bounds))
                    for key in POLICIES:
                        if key == "repeat":
                            continue
                        crop = {"joint": "hand", "joint_center": "center", "no_hand_region": "hand"}.get(key, key)
                        view = render(rgb, bounds.get(crop), key)
                        buf = io.BytesIO()
                        view.save(buf, "PNG", compress_level=2)
                        data = buf.getvalue()
                        digest = sha(data)
                        if digest+".png" not in z.NameToInfo:
                            z.writestr(digest+".png", data)
                        row["views"][key].append(digest)
                row["views"]["repeat"] = [row["views"]["full"][1]]*3
                mapping[tag] = row
                queue[tag] = row["views"]
        z.writestr("plan.json", json.dumps(queue, sort_keys=True))
    write(out/"key.json", mapping)
    print(len(mapping), "events", len({v["person"] for v in mapping.values()}), "people",
          Counter(v["split"] for v in mapping.values()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("annotations", "root", "output"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--check", action="store_true", help="Separate operator cohort")
    args = ap.parse_args()
    bundle(args.annotations, args.root, args.output, args.check)
