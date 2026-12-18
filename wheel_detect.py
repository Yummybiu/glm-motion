"""Additional control. Frozen COCO proposals, hand proximity and label-free geometry."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from evidence_frames import detect
from evidence_glm import sha, write
from procedure_audit import ensure
from wheel_baselines import reference, vector
from wheel_views import WIDTH, HEIGHT


def pack(meta, root, output):
    dirs = {p.parent.name: p.parent for p in root.rglob("hands.csv")}
    with zipfile.ZipFile(output, "x") as z:
        manifest = {}
        for t, row in sorted(meta.items()):
            images = {}
            for i, frame in enumerate(row["frames"]):
                data = (dirs[row["clip"]]/"rgb"/f"{frame['frame']:06d}.jpg").read_bytes()
                name = f"{t}-{i}.jpg"
                ensure(sha(data) == frame["sha"], "Wrong source frame")
                images[name] = frame["sha"]
                z.writestr(name, data)
            manifest[t] = images
        z.writestr("manifest.json", json.dumps(manifest, sort_keys=True))


def geometry(boxes, hands):
    valid = [np.array(h)/[WIDTH, HEIGHT] for h in hands if h is not None]
    coords = []
    for a, b, c, d, conf, _ in boxes:
        cx, cy = (a+c)/2/WIDTH, (b+d)/2/HEIGHT
        gap = min((float(np.linalg.norm(pt-[cx, cy])) for pt in valid), default=1.)
        coords.append([conf, cx, cy, (c-a)/WIDTH, (d-b)/HEIGHT, gap])
    best = max(coords, default=[0.]*5+[1.])
    nearest = min(coords, key=lambda v: v[5], default=[0.]*5+[1.])
    return ([len(boxes)] + best[:5], best[5:]+nearest)


def measure(dev, test, folder, root, model):
    bank = {k: v for k, v in dev.items() if v["split"] == "train"}
    ensure(len(bank) == 40 and len(test) == 38 and all(r["split"] == "test" for r in test.values())
           and not ({v["person"] for v in dev.values()} & {v["person"] for v in test.values()}),
           "Cohorts differ")
    meta = {**bank, **test}
    archive = folder/"coco.zip"
    if not archive.exists():
        pack(meta, root, archive)
    with zipfile.ZipFile(archive) as z:
        ensure(json.loads(z.read("manifest.json")) == {
            t: {f"{t}-{j}.jpg": f["sha"] for j, f in enumerate(r["frames"])} for t, r in meta.items()},
            "Stale pack")
    dest = folder/"coco.json"
    detect(archive, model, dest)
    observations = json.loads(dest.read_bytes())["frames"]
    from wheel_score import metrics
    data = {"boxes": {}, "pose_boxes": {}}
    hits = occupied = 0
    for t, r in meta.items():
        plain, fused, n = [], [], 0
        for j, f in enumerate(r["frames"]):
            boxes = observations[f"{t}-{j}.jpg"]["boxes"]
            n += int(bool(boxes))
            a, b = geometry(boxes, f["hands"])
            plain.extend(a)
            fused.extend(vector(f["hands"])+a+b)
        if t in test:
            hits += n
            occupied += int(n > 0)
        data["boxes"][t] = plain
        data["pose_boxes"][t] = fused
    counts = dict(nonempty_frames=hits, nonempty_windows=occupied, frames=3*len(test), windows=len(test))
    for name, vectors in data.items():
        counts[name] = {rule: metrics(test, {k: values[k] for k in test}, rule != "pair_nn")[0]
                        for rule, values in reference(meta, vectors, True).items()}
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("dev", "test", "root", "model"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    result = measure(json.loads((a.dev/"key.json").read_bytes()), json.loads((a.test/"key.json").read_bytes()),
                     a.test, a.root, a.model)
    write(a.test/"coco_counts.json", result)
