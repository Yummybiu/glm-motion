"""Separate unlabeled visual inputs, candidate proposals and the private event key."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from contact_track import read, require, save
from couple_cv import SIZE, predict
from couple_plan import sha_digest
from evidence_glm import sha

def hands_by_frame(path, times):
    """Some devices start after frame zero. Never use the row number for a join."""
    found = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source):
            if not row or not Path(row[0]).stem.isdigit():
                continue
            t = int(Path(row[0]).stem)
            if t not in times:
                continue
            require(t not in found and len(row) == 105)
            xy = np.array(row[1:], float).reshape(2, 26, 2)
            xy[(xy == 0).all(-1) | ~np.isfinite(xy).all(-1)] = np.nan
            found[t] = xy*np.array(SIZE)/[1280, 720]
    require(set(found) == set(times))
    return found


def center_times(labels, root):
    plan = read(root/"plan.json")
    require(sha_digest(read(root/"prior.json")) == plan["prior"])
    key, image_bank, jobs = {}, {}, {}
    acquired = set()
    for k, z in plan["pool"].items():
        require(z["person"] not in plan["development"])
        sensor = hands_by_frame(labels/k/"hands.csv", {e["views"][1] for e in z["events"].values()})
        for s, e in z["events"].items():
            ts = e["views"]
            require(len(ts) == len(set(ts)) == 3 and e["x"] <= ts[0] < ts[1] < ts[2] <= e["y"])
            require(ts[1]-ts[0] == ts[2]-ts[1])
            frames = []
            for t in ts:
                raw = (labels/k/"rgb"/f"{t:06d}.jpg").read_bytes()
                h = sha(raw)
                require(h not in acquired)
                with Image.open(BytesIO(raw)) as im:
                    require(im.size == (1280, 720))
                    view = im.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
                image_bank[h] = np.asarray(view)
                frames.append(h)
            h = frames[1]
            # Real camera stalls can duplicate a JPEG inside one event.
            # Keep all slots, but never allow a frame shared by two events.
            acquired.update(frames)
            hand = sensor[ts[1]].copy()
            hand[(hand < 0).any(-1) | (hand >= SIZE).any(-1)] = np.nan
            jobs[h] = (frames, hand)
            key[h] = dict(k=k, s=s, frames=frames)
    save(root/"key.json", key)
    with ZipFile(root/"frames.zip", "w") as z:
        for h in sorted(image_bank):
            buf = BytesIO()
            Image.fromarray(image_bank[h]).save(buf, "PNG")
            z.writestr(ZipInfo(h+".png"), buf.getvalue())
    return jobs, image_bank


def run(labels, root):
    import cv2
    cv2.setNumThreads(1)
    jobs, images = center_times(labels, root)
    meta = dict(inputs=sha((root/"frames.zip").read_bytes()), key=sha((root/"key.json").read_bytes()),
                plan=sha((root/"plan.json").read_bytes()), cv=sha(Path(__file__).with_name("couple_cv.py").read_bytes()),
                code=sha(Path(__file__).read_bytes()), opencv=cv2.__version__)
    dest = root/"candidates.json"
    state = read(dest) if dest.exists() else dict(meta=meta, rows={})
    require(state["meta"] == meta)
    for i, h in enumerate(sorted(jobs)):
        if h in state["rows"]:
            continue
        frames, hand = jobs[h]
        r = predict([images[g] for g in frames], hand)
        state["rows"][h] = r
        if (i+1) % 10 == 0 or i+1 == len(jobs):
            print("ready", i+1, len(jobs), flush=True)
            save(dest, state)
    require(set(state["rows"]) == set(jobs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("labels", type=Path)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
